module main

import corpus
import os

struct VPubFnEntry {
	dir     string
	rel     string
	fn_name string
}

struct CuTestWorkerOut {
mut:
	covered_es []string
	no_assert  []string
}

fn extract_v_pub_fns_from_buf(rel string, data []u8, mut out []VPubFnEntry) {
	mut dir := '.'
	if idx := rel.last_index('/') {
		dir = rel[..idx]
	}
	n := data.len
	mut i := 0
	for i < n {
		// Check line start for `pub fn `
		line_start := i
		mut line_end := i
		for line_end < n && data[line_end] != `\n` {
			line_end++
		}
		if line_end - line_start > 8 && data[line_start] == `p` && data[line_start + 1] == `u`
			&& data[line_start + 2] == `b` && data[line_start + 3] == ` `
			&& data[line_start + 4] == `f` && data[line_start + 5] == `n`
			&& data[line_start + 6] == ` ` {
			mut p := line_start + 7
			// Optional receiver `(...) `
			if p < line_end && data[p] == `(` {
				for p < line_end && data[p] != `)` {
					p++
				}
				if p < line_end && data[p] == `)` {
					p++
					if p < line_end && data[p] == ` ` {
						p++
					}
				}
			}
			id_start := p
			for p < line_end && corpus.is_ident_char(data[p]) {
				p++
			}
			if p > id_start && p < line_end && data[p] == `(` {
				fn_name := data[id_start..p].bytestr()
				out << VPubFnEntry{
					dir:     dir
					rel:     rel
					fn_name: fn_name
				}
			}
		}
		i = line_end + 1
	}
}

fn extract_cuda_exports_from_headers(header_file string) []string {
	mut header_files := []string{}
	if os.is_file(header_file) {
		header_files << header_file
	}
	split_dir := os.dir(header_file) + '/es_kernels'
	if os.is_dir(split_dir) {
		for full in corpus.walk_corpus(split_dir, corpus.default_skip_dirs()) {
			if full.ends_with('.h') && os.is_file(full) {
				header_files << full
			}
		}
	}
	mut seen := map[string]bool{}
	mut exports := []string{}
	for hf in header_files {
		mut mf := corpus.open_mapped_file(hf) or { continue }
		data := mf.bytes()
		stripped := strip_to_code_bytes(data, .lang_c)
		mf.close()
		// Scan line-by-line, skip preprocessor directives and typedef lines
		mut i := 0
		n := stripped.len
		for i < n {
			mut line_end := i
			for line_end < n && stripped[line_end] != `\n` {
				line_end++
			}
			mut p := i
			for p < line_end && is_space(stripped[p]) {
				p++
			}
			if p < line_end && stripped[p] != `#` {
				line_str := stripped[p..line_end].bytestr()
				if !line_str.contains('typedef') {
					extract_es_calls_in_slice(stripped[p..line_end], mut seen, mut exports)
				}
			}
			i = line_end + 1
		}
	}
	exports.sort()
	return exports
}

fn extract_es_calls_in_slice(buf []u8, mut seen map[string]bool, mut out []string) {
	n := buf.len
	mut i := 0
	for i < n {
		if i + 3 < n && buf[i] == `e` && buf[i + 1] == `s` && buf[i + 2] == `_`
			&& (i == 0 || !corpus.is_ident_char(buf[i - 1])) {
			start := i
			i += 3
			for i < n && corpus.is_ident_char(buf[i]) {
				i++
			}
			mut q := i
			for q < n && is_space(buf[q]) {
				q++
			}
			if q < n && buf[q] == `(` {
				view := unsafe { tos(&buf[start], i - start) }
				if view !in seen {
					key := view.clone()
					seen[key] = true
					out << key
				}
			}
		} else {
			i++
		}
	}
}

fn has_cu_assert_pattern(code []u8) bool {
	n := code.len
	mut i := 0
	for i < n {
		if is_ident_start(code[i]) {
			start := i
			i++
			for i < n && corpus.is_ident_char(code[i]) {
				i++
			}
			tok := unsafe { tos(&code[start], i - start) }
			if tok == 'assert' || tok == 'max_err' || tok == 'max_abs' || tok == 'rel_l2'
				|| tok == 'tol' || tok == 'err' {
				return true
			}
			if tok.contains('CHECK') || tok.contains('ASSERT') || tok.contains('FAIL')
				|| tok.contains('EXPECT') {
				return true
			}
			if tok == 'exit' {
				mut q := i
				for q < n && is_space(code[q]) {
					q++
				}
				if q < n && code[q] == `(` {
					q++
					for q < n && is_space(code[q]) {
						q++
					}
					if q < n && code[q] == `1` {
						q++
						for q < n && is_space(code[q]) {
							q++
						}
						if q < n && code[q] == `)` {
							return true
						}
					}
				}
			}
		} else {
			i++
		}
	}
	return false
}

fn run_symbol_coverage(repo_root string, report_only bool) int {
	clean_root := repo_root.trim_right('/')
	src_dir := '${clean_root}/src'
	header_file := '${clean_root}/kernels/include/es_kernels.h'
	header_dir := '${clean_root}/kernels/include/es_kernels'
	cuda_tests_dir := '${clean_root}/tests/cuda'

	for req in [src_dir, cuda_tests_dir] {
		if !os.exists(req) {
			eprintln('FATAL: required path missing: ${req}')
			return 2
		}
	}
	if !os.is_file(header_file) && !os.is_dir(header_dir) {
		eprintln('FATAL: required header path missing: ${header_dir} (or ${header_file})')
		return 2
	}

	all_src_files := corpus.walk_corpus(src_dir, corpus.default_skip_dirs())
	mut v_src_files := []string{cap: 512}
	mut v_test_files := []string{cap: 512}
	for f in all_src_files {
		base := os.base(f)
		if base.ends_with('_test.v') {
			v_test_files << f
		} else if base.ends_with('.v') {
			v_src_files << f
		}
	}
	if v_src_files.len == 0 {
		eprintln('FATAL: no non-test .v files found under ${src_dir}')
		return 2
	}

	src_prefix := src_dir + '/'
	pub_chunks := corpus.parallel_map[[]VPubFnEntry](v_src_files, fn [src_prefix] (chunk []string) []VPubFnEntry {
		mut out := []VPubFnEntry{}
		for f in chunk {
			rel := if f.starts_with(src_prefix) { f[src_prefix.len..] } else { f }
			mut mf := corpus.open_mapped_file(f) or { continue }
			extract_v_pub_fns_from_buf(rel, mf.bytes(), mut out)
			mf.close()
		}
		return out
	})

	mut seen_pub := map[string]bool{}
	mut pub_fns := []VPubFnEntry{cap: 2048}
	for ch in pub_chunks {
		for e in ch {
			k := '${e.dir}\t${e.rel}\t${e.fn_name}'
			if k !in seen_pub {
				seen_pub[k] = true
				pub_fns << e
			}
		}
	}
	if pub_fns.len == 0 {
		eprintln('FATAL: extracted 0 pub fn symbols from ${src_dir}')
		return 2
	}

	// Parallel inverted identifier index over all *_test.v files
	ident_maps := corpus.parallel_map[map[string]bool](v_test_files, fn (chunk []string) map[string]bool {
		mut local_seen := map[string]bool{}
		for f in chunk {
			mut mf := corpus.open_mapped_file(f) or { continue }
			data := mf.bytes()
			if data.len > 0 {
				stripped := strip_to_code_bytes(data, .lang_v)
				extract_idents_into(stripped, mut local_seen)
			}
			mf.close()
		}
		return local_seen
	})
	mut test_idents := map[string]bool{}
	for lm in ident_maps {
		for k, _ in lm {
			test_idents[k] = true
		}
	}

	mut dir_total := map[string]int{}
	mut dir_cov := map[string]int{}
	mut v_missing := []string{}
	for e in pub_fns {
		dir_total[e.dir] = dir_total[e.dir] + 1
		if e.fn_name in test_idents {
			dir_cov[e.dir] = dir_cov[e.dir] + 1
		} else {
			v_missing << '${e.rel}:${e.fn_name}'
		}
	}
	v_missing.sort()
	mut dirs := dir_total.keys()
	dirs.sort()

	mut overall_fail := false
	println('=== Check 1: V Symbol-Level Coverage (pub fn) ===')
	for d in dirs {
		cov := dir_cov[d]
		tot := dir_total[d]
		println('  ${d:-28} ${cov:4}/${tot:-4}')
	}
	v_covered := pub_fns.len - v_missing.len
	println('  TOTAL V pub fn: ${v_covered}/${pub_fns.len} (missing: ${v_missing.len})')
	if v_missing.len > 0 {
		println('  Uncovered V pub fn (file:fn):')
		for m in v_missing {
			println('    ${m}')
		}
		overall_fail = true
	}

	// Check 2: CUDA Kernel Test Depth
	cuda_exports := extract_cuda_exports_from_headers(header_file)
	if cuda_exports.len == 0 {
		eprintln('FATAL: extracted 0 es_* exports from ${header_dir} (and optional ${header_file})')
		return 2
	}

	all_cuda_files := corpus.walk_corpus(cuda_tests_dir, corpus.default_skip_dirs())
	mut cuda_test_files := []string{cap: 256}
	for f in all_cuda_files {
		base := os.base(f)
		if base.starts_with('test_') && base.ends_with('.cu') {
			cuda_test_files << f
		}
	}

	cu_outs := corpus.parallel_map[CuTestWorkerOut](cuda_test_files, fn (chunk []string) CuTestWorkerOut {
		mut out := CuTestWorkerOut{}
		mut local_es := map[string]bool{}
		for f in chunk {
			mut mf := corpus.open_mapped_file(f) or { continue }
			data := mf.bytes()
			stripped := strip_to_code_bytes(data, .lang_c)
			mf.close()
			if has_cu_assert_pattern(stripped) {
				extract_es_calls_in_slice(stripped, mut local_es, mut out.covered_es)
			} else {
				out.no_assert << f
			}
		}
		return out
	})

	mut cuda_covered_set := map[string]bool{}
	mut no_assert_files := []string{}
	for co in cu_outs {
		for s in co.covered_es {
			cuda_covered_set[s] = true
		}
		for nf in co.no_assert {
			no_assert_files << nf
		}
	}
	no_assert_files.sort()

	mut cuda_missing := []string{}
	for sym in cuda_exports {
		if sym !in cuda_covered_set {
			cuda_missing << sym
		}
	}
	cuda_covered_cnt := cuda_exports.len - cuda_missing.len
	println('=== Check 2: CUDA Kernel Test Depth (es_* in test_*.cu) ===')
	println('  TOTAL CUDA es_* kernels: ${cuda_covered_cnt}/${cuda_exports.len} (missing: ${cuda_missing.len})')
	if no_assert_files.len > 0 {
		println('  WARNING: CUDA test files without recognized assertions (excluded from coverage):')
		for nf in no_assert_files {
			println('    ${nf}')
		}
		overall_fail = true
	}
	if cuda_missing.len > 0 {
		println('  Uncovered CUDA es_* kernels:')
		for m in cuda_missing {
			println('    ${m}')
		}
		overall_fail = true
	}

	if overall_fail {
		if report_only {
			println('VERDICT: REPORT-ONLY (gaps remain: V=${v_missing.len}, CUDA=${cuda_missing.len})')
			return 0
		}
		eprintln('VERDICT: RED (symbol-level coverage gaps: V=${v_missing.len}, CUDA=${cuda_missing.len})')
		return 1
	}
	println('VERDICT: GREEN (V=${v_covered}/${pub_fns.len}, CUDA=${cuda_covered_cnt}/${cuda_exports.len})')
	return 0
}
