module main

import escape
import corpus
import crypto.sha256
import os

const ns_max_files = 16
const ns_max_loc = 12000
const ns_tool_version = 'check_no_monoliths_ns_v1'
const ns_drop_pct = 85

struct MonolithHit {
	rel string
	loc int
}

struct NsBaselineRow {
	files int
	loc   int
	date  string
}

struct NsFileStat {
	dir string
	loc int
	err string
}

fn ns_is_valid_date(s string) bool {
	if s.len != 10 || s[4] != `-` || s[7] != `-` {
		return false
	}
	for idx in [0, 1, 2, 3, 5, 6, 8, 9] {
		if s[idx] < `0` || s[idx] > `9` {
			return false
		}
	}
	y := s[0..4].int()
	m := s[5..7].int()
	d := s[8..10].int()
	if y < 1 || m < 1 || m > 12 || d < 1 {
		return false
	}
	mut max_d := 31
	match m {
		4, 6, 9, 11 { max_d = 30 }
		2 {
			leap := (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
			max_d = if leap { 29 } else { 28 }
		}
		else {}
	}
	return d <= max_d
}

fn ns_parse_nonneg_i32(s string) !int {
	if s.len == 0 {
		return error('empty integer')
	}
	mut acc := i64(0)
	for i := 0; i < s.len; i++ {
		if s[i] < `0` || s[i] > `9` {
			return error('non-digit')
		}
		acc = acc * 10 + i64(s[i] - `0`)
		if acc > i64(2147483647) {
			return error('integer overflow')
		}
	}
	return int(acc)
}

fn ns_is_hex_sha(s string) bool {
	if s.len != 40 && s.len != 64 {
		return false
	}
	for i := 0; i < s.len; i++ {
		c := s[i]
		if !((c >= `0` && c <= `9`) || (c >= `a` && c <= `f`)) {
			return false
		}
	}
	return true
}

fn ns_count_wc_lines(data []u8) int {
	if data.len == 0 {
		return 0
	}
	mut c := corpus.count_newlines_fast(data)
	if data[data.len - 1] != `\n` {
		c--
	}
	return c
}

fn ns_compute_digest(content string) string {
	mut lines := []string{}
	for raw in content.split('\n') {
		line := raw.trim_right('\r')
		if line.trim_space().len == 0 {
			continue
		}
		if line.starts_with('#') && line[1..].trim_left(' \t').starts_with('entries_sha256:') {
			continue
		}
		lines << line
	}
	joined := if lines.len > 0 { lines.join('\n') + '\n' } else { '' }
	return sha256.sum(joined.bytes()).hex()
}

fn ns_is_prod_file(rel string) bool {
	if rel == 'tools/goldens' || rel.starts_with('tools/goldens/')
		|| rel == 'src/loader/exlr8_vectors' || rel.starts_with('src/loader/exlr8_vectors/')
		|| rel == 'src/loader/fitq_vectors' || rel.starts_with('src/loader/fitq_vectors/') {
		return false
	}
	base := os.base(rel)
	if base.starts_with('.') || rel == 'src/server/admin/admin_assets.v' {
		return false
	}
	for tsuf in ['_test.v', '_test.cu', '_test.cuh', '_test.c', '_test.h', '_test.sh', '_test.js',
		'_test.ts', '_test.tsx', '_test.jsx'] {
		if base.ends_with(tsuf) {
			return false
		}
	}
	if base == 'Makefile' || base == 'v.mod' {
		return true
	}
	for ext in ['.v', '.cu', '.cuh', '.c', '.h', '.cpp', '.hpp', '.cc', '.hh', '.sh', '.bash',
		'.js', '.mjs', '.cjs', '.ts', '.mts', '.cts', '.tsx', '.jsx', '.html', '.htm', '.css',
		'.scss', '.svg', '.sql', '.yaml', '.yml', '.toml'] {
		if base.ends_with(ext) {
			return true
		}
	}
	return false
}

fn collect_namespace_size_stats(clean_root string) !(map[string]int, map[string]int, int, int) {
	prefix := if clean_root == '/' { '/' } else { clean_root + '/' }
	mut prod_files := []string{cap: 1024}
	mut roots_found := 0
	for r in ['src', 'kernels', 'scripts', 'tools', 'web'] {
		dir := if clean_root == '/' { '/${r}' } else { '${clean_root}/${r}' }
		if !os.is_dir(dir) {
			continue
		}
		roots_found++
		for f in corpus.walk_corpus(dir, ['.git']) {
			rel := if f.starts_with(prefix) { f[prefix.len..] } else { f }
			if ns_is_prod_file(rel) {
				prod_files << f
			}
		}
	}
	if roots_found == 0 {
		return error('zero scannable root directories under ${clean_root}')
	}
	prod_files.sort()
	chunks := corpus.parallel_map[[]NsFileStat](prod_files, fn [prefix] (chunk []string) []NsFileStat {
		mut out := []NsFileStat{cap: chunk.len}
		for f in chunk {
			rel := if f.starts_with(prefix) { f[prefix.len..] } else { f }
			d := if s := rel.last_index('/') { rel[..s] } else { '.' }
			mut mf := corpus.open_mapped_file(f) or {
				out << NsFileStat{
					dir: d
					err: err.msg()
				}
				continue
			}
			loc := ns_count_wc_lines(mf.bytes())
			mf.close()
			out << NsFileStat{
				dir: d
				loc: loc
			}
		}
		return out
	})
	mut dir_files := map[string]int{}
	mut dir_loc := map[string]int{}
	mut live_files := 0
	for ch in chunks {
		for st in ch {
			if st.err.len > 0 {
				return error('unreadable file in ${st.dir}: ${st.err}')
			}
			dir_files[st.dir] = dir_files[st.dir] + 1
			dir_loc[st.dir] = dir_loc[st.dir] + st.loc
			live_files++
		}
	}
	return dir_files, dir_loc, dir_files.len, live_files
}

fn run_namespace_size(repo_root string, ns_baseline string, today string) int {
	if !ns_is_valid_date(today) {
		eprintln("FAIL: invalid --today date '${today}' (expected YYYY-MM-DD)")
		return 1
	}
	mut clean_root := repo_root.trim_right('/')
	if clean_root.len == 0 {
		clean_root = '/'
	}
	if ns_baseline.len == 0 || !os.is_file(ns_baseline) {
		eprintln('FAIL: Check 6 missing namespace baseline ${ns_baseline}')
		return 1
	}
	content := os.read_file(ns_baseline) or {
		eprintln('FAIL: Check 6 unreadable namespace baseline ${ns_baseline}: ${err}')
		return 1
	}
	mut hdr := map[string]string{}
	mut bl := map[string]NsBaselineRow{}
	mut fail := 0
	mut line_no := 0
	for raw_nl in content.split('\n') {
		line_no++
		raw := raw_nl.trim_right('\r')
		if raw.len == 0 {
			continue
		}
		if raw.starts_with('#') {
			body := raw[1..].trim_left(' \t')
			if ci := body.index(':') {
				k := body[..ci].trim_space()
				v := body[ci + 1..].trim_space()
				if k.len > 0 {
					if k in hdr {
						eprintln("FAIL: Check 6 duplicate baseline header key '${k}' at line ${line_no}")
						return 1
					}
					hdr[k] = v
				}
			}
			continue
		}
		cols := raw.split('\t')
		if cols.len != 8 {
			eprintln('FAIL: Check 6 malformed baseline row at line ${line_no} (expected 8 TSV columns)')
			return 1
		}
		for c in cols {
			if c.trim_space().len == 0 {
				eprintln('FAIL: Check 6 empty TSV field at line ${line_no}')
				return 1
			}
		}
		row_files := ns_parse_nonneg_i32(cols[1]) or {
			eprintln("FAIL: Check 6 invalid prod_files for '${cols[0]}' at line ${line_no}: ${err}")
			return 1
		}
		row_loc := ns_parse_nonneg_i32(cols[2]) or {
			eprintln("FAIL: Check 6 invalid prod_loc for '${cols[0]}' at line ${line_no}: ${err}")
			return 1
		}
		if !ns_is_valid_date(cols[5]) {
			eprintln("FAIL: Check 6 malformed target_date '${cols[5]}' for '${cols[0]}' at line ${line_no}")
			return 1
		}
		if !ns_is_hex_sha(cols[6]) {
			eprintln("FAIL: Check 6 invalid commit_sha '${cols[6]}' for '${cols[0]}' at line ${line_no}")
			return 1
		}
		if cols[7] != ns_tool_version {
			eprintln("FAIL: Check 6 STALE_BASELINE tool_version mismatch for '${cols[0]}': '${cols[7]}' != '${ns_tool_version}'")
			fail = 1
		}
		if cols[0] in bl {
			eprintln("FAIL: Check 6 duplicate baseline entry '${cols[0]}' at line ${line_no}")
			return 1
		}
		bl[cols[0]] = NsBaselineRow{
			files: row_files
			loc:   row_loc
			date:  cols[5]
		}
	}
	req_keys := ['baseline_id', 'snapshot_state', 'commit_sha', 'generated_at_utc', 'tool_version',
		'rule_set_version', 'max_files', 'max_loc', 'scanned_dirs', 'scanned_files', 'entries_sha256']
	for rk in req_keys {
		if rk !in hdr || hdr[rk].len == 0 {
			eprintln('FAIL: Check 6 incomplete baseline metadata header (${rk}) in ${ns_baseline}')
			return 1
		}
	}
	hcs := hdr['commit_sha']
	if !ns_is_hex_sha(hcs) {
		eprintln("FAIL: Check 6 invalid header commit_sha '${hcs}'")
		return 1
	}
	htv := hdr['tool_version']
	if htv != ns_tool_version {
		eprintln("FAIL: Check 6 STALE_BASELINE header tool_version '${htv}' != '${ns_tool_version}'")
		fail = 1
	}
	hmf := hdr['max_files']
	hml := hdr['max_loc']
	if hmf != ns_max_files.str() || hml != ns_max_loc.str() {
		eprintln('FAIL: Check 6 CEILING_TAMPER baseline max_files=${hmf} max_loc=${hml} (expected ${ns_max_files}/${ns_max_loc})')
		fail = 1
	}
	hsd := hdr['scanned_dirs']
	hsf := hdr['scanned_files']
	hdr_dirs := ns_parse_nonneg_i32(hsd) or {
		eprintln('FAIL: Check 6 malformed scanned_dirs=${hsd}: ${err}')
		return 1
	}
	hdr_files := ns_parse_nonneg_i32(hsf) or {
		eprintln('FAIL: Check 6 malformed scanned_files=${hsf}: ${err}')
		return 1
	}
	if hdr_dirs == 0 || hdr_files == 0 {
		eprintln('FAIL: Check 6 invalid zero denominator in baseline metadata')
		return 1
	}
	hsha := hdr['entries_sha256']
	actual_sha := ns_compute_digest(content)
	if actual_sha != hsha {
		eprintln('FAIL: Check 6 BASELINE_TAMPER entries_sha256 mismatch (header=${hsha}, actual=${actual_sha})')
		fail = 1
	}
	if fail != 0 {
		return 1
	}
	dir_files, dir_loc, live_dirs, live_files := collect_namespace_size_stats(clean_root) or {
		eprintln('FAIL: Check 6 ${err}')
		return 1
	}
	if live_dirs == 0 || live_files == 0 {
		eprintln('FAIL: Check 6 scanned 0 dirs or 0 prod files (positive control failed)')
		return 1
	}
	if i64(live_dirs) * 100 < i64(hdr_dirs) * i64(ns_drop_pct) {
		eprintln('FAIL: Check 6 DENOMINATOR_DROP scanned_dirs dropped from ${hdr_dirs} to ${live_dirs} (< ${ns_drop_pct}%)')
		fail = 1
	}
	if i64(live_files) * 100 < i64(hdr_files) * i64(ns_drop_pct) {
		eprintln('FAIL: Check 6 DENOMINATOR_DROP scanned_files dropped from ${hdr_files} to ${live_files} (< ${ns_drop_pct}%)')
		fail = 1
	}
	mut dir_keys := dir_files.keys()
	dir_keys.sort()
	mut ns_over := 0
	mut ns_shrunk := 0
	for d in dir_keys {
		lf := dir_files[d]
		ll := dir_loc[d]
		if d in bl {
			b := bl[d]
			if lf > b.files || ll > b.loc {
				eprintln('FAIL: Check 6 namespace ${d} grew over baseline (${lf}/${ll} > ${b.files}/${b.loc})')
				fail = 1
			}
			if lf > ns_max_files || ll > ns_max_loc {
				ns_over++
				if today > b.date {
					eprintln('FAIL: Check 6 STALE_BASELINE overdue target_date ${b.date} (today=${today}) for ${d} (${lf}/${ll})')
					fail = 1
				}
			} else {
				ns_shrunk++
			}
		} else if lf > ns_max_files || ll > ns_max_loc {
			eprintln('FAIL: Check 6 unlisted oversized namespace ${d} (${lf} files, ${ll} loc; ceiling ${ns_max_files}/${ns_max_loc})')
			fail = 1
		}
	}
	if fail != 0 {
		return 1
	}
	println('ns_dirs=${live_dirs}, ns_files=${live_files}, ns_baselined=${bl.len}, ns_over=${ns_over}, ns_shrunk=${ns_shrunk}')
	return 0
}

fn run_monoliths(repo_root string, max_loc int) int {
	clean_root := repo_root.trim_right('/')
	scan_roots := ['src', 'kernels', 'tests', 'scripts']
	mut all_files := []string{cap: 1500}
	skip := corpus.default_skip_dirs()
	for sr in scan_roots {
		dir := '${clean_root}/${sr}'
		if os.is_dir(dir) {
			files := corpus.walk_corpus(dir, skip)
			for f in files {
				if f.ends_with('.v') || f.ends_with('.cu') || f.ends_with('.cuh')
					|| f.ends_with('.c') || f.ends_with('.h') || f.ends_with('.sh') {
					all_files << f
				}
			}
		}
	}

	prefix := clean_root + '/'
	worker_hits := corpus.parallel_map[[]MonolithHit](all_files, fn [prefix, max_loc] (chunk []string) []MonolithHit {
		mut hits := []MonolithHit{}
		for f in chunk {
			mut mf := corpus.open_mapped_file(f) or { continue }
			loc := corpus.count_newlines_fast(mf.bytes())
			mf.close()
			if loc > max_loc {
				rel := if f.starts_with(prefix) { f[prefix.len..] } else { f }
				hits << MonolithHit{
					rel: rel
					loc: loc
				}
			}
		}
		return hits
	})

	mut violations := []MonolithHit{}
	for wh in worker_hits {
		for h in wh {
			violations << h
		}
	}
	violations.sort(a.rel < b.rel)

	if violations.len > 0 {
		for v in violations {
			eprintln('FAIL [monolith] ${v.rel}: ${v.loc} LOC > max ${max_loc}')
		}
		eprintln('VERDICT: RED (${violations.len} monolith violations across ${all_files.len} files)')
		return 1
	}
	println('[PASS] monoliths (0 violations > ${max_loc} LOC across ${all_files.len} files)')
	return 0
}

fn print_usage() {
	eprintln('Usage: es_gate_scan <subcommand> <repo_root> [options]')
	eprintln('Subcommands:')
	eprintln('  public-hygiene <repo_root> [--files <file1> ...]')
	eprintln('  symbol-coverage <repo_root> [--report-only]')
	eprintln('  zero-unwired <repo_root> [--report-only] [--json]')
	eprintln('  monoliths <repo_root> [--max-loc 1500]')
	eprintln('  namespace-size <repo_root> [--ns-baseline <path>] --today YYYY-MM-DD')
	eprintln('  arch-health <repo_root> [--json]')
	eprintln('  escape-rca <repo_root> [--with-ext] [--no-ext]')
	eprintln('  escape-rca-ext <repo_root>')
	eprintln('  safety-lint <repo_root> [--files <file1> ...]')
	eprintln('  scan-all <repo_root> [--profile-json] [--max-loc 1500] [--baseline <path>]')
	eprintln('  check-placeholders <repo_root> [--files <file1> ...]')
	eprintln('  check-egress-allowlist <repo_root> [--files <file1> ...]')
	eprintln('  check-pipes <repo_root> [--files <file1> ...]')
}

fn main() {
	args := os.args[1..]
	if args.len < 2 {
		print_usage()
		exit(2)
	}
	cmd := args[0]
	repo_root := args[1]
	rest := args[2..]

	match cmd {
		'public-hygiene' {
			mut explicit_files := []string{}
			mut i := 0
			for i < rest.len {
				if rest[i] == '--files' {
					i++
					for i < rest.len && !rest[i].starts_with('--') {
						explicit_files << rest[i]
						i++
					}
				} else {
					i++
				}
			}
			exit(run_public_hygiene(repo_root, explicit_files))
		}
		'symbol-coverage' {
			mut report_only := false
			for a in rest {
				if a == '--report-only' {
					report_only = true
				}
			}
			exit(run_symbol_coverage(repo_root, report_only))
		}
		'zero-unwired' {
			mut report_only := false
			mut json_out := false
			for a in rest {
				if a == '--report-only' {
					report_only = true
				} else if a == '--json' {
					json_out = true
				}
			}
			exit(run_zero_unwired(repo_root, report_only, json_out))
		}
		'monoliths' {
			mut max_loc := 1500
			mut i := 0
			for i < rest.len {
				if rest[i] == '--max-loc' && i + 1 < rest.len {
					max_loc = rest[i + 1].int()
					i += 2
				} else {
					i++
				}
			}
			exit(run_monoliths(repo_root, max_loc))
		}
		'namespace-size' {
			mut clean_r := repo_root.trim_right('/')
			if clean_r.len == 0 {
				clean_r = '/'
			}
			mut ns_bl := if clean_r == '/' {
				'/scripts/gates/data/namespace_size.baseline'
			} else {
				'${clean_r}/scripts/gates/data/namespace_size.baseline'
			}
			mut today := ''
			mut i := 0
			for i < rest.len {
				match rest[i] {
					'--ns-baseline' {
						if i + 1 >= rest.len || rest[i + 1].len == 0 {
							eprintln('FATAL: --ns-baseline requires a path argument')
							exit(2)
						}
						ns_bl = rest[i + 1]
						i += 2
					}
					'--today' {
						if i + 1 >= rest.len || rest[i + 1].len == 0 {
							eprintln('FATAL: --today requires a YYYY-MM-DD argument')
							exit(2)
						}
						today = rest[i + 1]
						i += 2
					}
					else {
						eprintln('FATAL: unknown namespace-size option: ${rest[i]}')
						exit(2)
					}
				}
			}
			exit(run_namespace_size(clean_r, ns_bl, today))
		}
		'arch-health' {
			mut json_out := false
			for a in rest {
				if a == '--json' {
					json_out = true
				}
			}
			exit(run_arch_health(repo_root, json_out))
		}
		'escape-rca' {
			mut force_ext := false
			mut no_ext := false
			for a in rest {
				if a == '--with-ext' {
					force_ext = true
				} else if a == '--no-ext' {
					no_ext = true
				}
			}
			exit(escape.run_escape_rca(repo_root, force_ext, no_ext))
		}
		'escape-rca-ext' {
			exit(escape.run_escape_rca_ext(repo_root))
		}
		'safety-lint' {
			mut explicit_files := []string{}
			mut i := 0
			for i < rest.len {
				if rest[i] == '--files' {
					i++
					for i < rest.len && !rest[i].starts_with('--') {
						explicit_files << rest[i]
						i++
					}
				} else {
					i++
				}
			}
			exit(run_safety_lint(repo_root, explicit_files))
		}
		'scan-all' {
			mut profile_json := false
			mut max_loc := 1500
			mut baselines := []string{}
			mut i := 0
			for i < rest.len {
				match rest[i] {
					'--profile-json' {
						profile_json = true
						i++
					}
					'--max-loc' {
						if i + 1 >= rest.len {
							eprintln('FATAL: --max-loc requires a positive integer argument')
							exit(2)
						}
						raw_max := rest[i + 1]
						parsed_max := raw_max.int()
						if parsed_max <= 0 || parsed_max.str() != raw_max {
							eprintln('FATAL: invalid --max-loc value: ${raw_max} (expected positive integer)')
							exit(2)
						}
						max_loc = parsed_max
						i += 2
					}
					'--baseline' {
						if i + 1 >= rest.len || rest[i + 1].len == 0 {
							eprintln('FATAL: --baseline requires a path argument')
							exit(2)
						}
						baselines << rest[i + 1]
						i += 2
					}
					else {
						eprintln('FATAL: unknown scan-all option: ${rest[i]}')
						print_usage()
						exit(2)
					}
				}
			}
			exit(run_scan_all(repo_root, profile_json, max_loc, baselines))
		}
		'check-placeholders' {
			mut explicit_files := []string{}
			mut i := 0
			for i < rest.len {
				if rest[i] == '--files' {
					i++
					for i < rest.len && !rest[i].starts_with('--') {
						explicit_files << rest[i]
						i++
					}
				} else {
					eprintln('FATAL: unknown check-placeholders option: ${rest[i]}')
					exit(2)
				}
			}
			exit(run_check_placeholders(repo_root, explicit_files))
		}
		'check-egress-allowlist' {
			mut explicit_files := []string{}
			mut i := 0
			for i < rest.len {
				if rest[i] == '--files' {
					i++
					for i < rest.len && !rest[i].starts_with('--') {
						explicit_files << rest[i]
						i++
					}
				} else {
					eprintln('FATAL: unknown check-egress-allowlist option: ${rest[i]}')
					exit(2)
				}
			}
			exit(run_check_egress_allowlist(repo_root, explicit_files))
		}
		'check-pipes' {
			mut explicit_files := []string{}
			mut i := 0
			for i < rest.len {
				if rest[i] == '--files' {
					i++
					for i < rest.len && !rest[i].starts_with('--') {
						explicit_files << rest[i]
						i++
					}
				} else {
					eprintln('FATAL: unknown check-pipes option: ${rest[i]}')
					exit(2)
				}
			}
			exit(run_check_pipes(repo_root, explicit_files))
		}
		else {
			eprintln('Unknown subcommand: ${cmd}')
			print_usage()
			exit(2)
		}
	}
}
