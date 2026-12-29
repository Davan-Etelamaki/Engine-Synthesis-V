// Scope: Single-pass hook-capability gate scanner with per-checker millisecond
// profiling JSON, O(E log E) overlap deduplication, and UNUSEDIGNORE detection
// for dead baseline entries and stale inline ignore directives.
module main

import corpus
import os
import time

struct ScanFinding {
mut:
	rule       string
	file       string
	line       int
	end_line   int
	severity   string // 'error' | 'warn'
	detail     string
	checker_id string
}

struct CheckerCapability {
	id         string
	extensions []string // e.g. ['.v', '.cu'] or ['*']
	roles      []string // 'src' | 'kernels' | 'tests' | 'scripts' | 'web' | 'other' | 'any'
}

struct CheckerProfile {
pub mut:
	id           string
	files_seen   int
	findings_raw int
	elapsed_ms   f64
	status       string // 'pass' | 'fail' | 'warn'
}

struct UnusedIgnoreEntry {
pub mut:
	source string
	line   int
	entry  string
	reason string
}

struct BaselineEntry {
	source string
	line   int
	raw    string
	rule   string
	target string
}

struct InlineIgnoreRef {
	file string
	line int
	rule string
}

struct ScanAllReport {
pub mut:
	repo_root           string
	files_scanned       int
	total_elapsed_ms    f64
	raw_findings        int
	deduped_findings    int
	overlap_removed     int
	unused_ignore_count int
	status              string
	checkers            []CheckerProfile
	dispositions        []HookDisposition
	findings            []ScanFinding
	unused_ignores      []UnusedIgnoreEntry
}

struct ScanAllWorkerOut {
mut:
	files_scanned       int
	findings            []ScanFinding
	inline_ignores      []InlineIgnoreRef
	arch_facts          []ArchFileFacts
	pub_fns             []VPubFnEntry
	test_idents         map[string]bool
	cuda_covered_es     []string
	cuda_no_assert      []string
	unwired_facts       RepoScanFacts
	mod_has_test        map[string]bool
	struct_fields_exist map[string]bool
	file_idents         map[string]map[string]bool
	checker_ns          map[string]i64
	checker_files       map[string]int
	checker_findings    map[string]int
}

fn scan_all_capabilities() []CheckerCapability {
	return [
		CheckerCapability{
			id:         'public-hygiene'
			extensions: ['*']
			roles:      ['any']
		},
		CheckerCapability{
			id:         'monoliths'
			extensions: ['.v', '.cu', '.cuh', '.c', '.h', '.sh']
			roles:      ['src', 'kernels', 'tests', 'scripts']
		},
		CheckerCapability{
			id:         'safety-lint'
			extensions: ['.v', '.cu', '.cuh', '.c', '.h']
			roles:      ['src', 'kernels']
		},
		CheckerCapability{
			id:         'arch-health'
			extensions: ['.v']
			roles:      ['src']
		},
		CheckerCapability{
			id:         'symbol-coverage'
			extensions: ['.v', '.cu']
			roles:      ['src', 'tests']
		},
		CheckerCapability{
			id:         'zero-unwired'
			extensions: ['.v']
			roles:      ['src']
		},
		CheckerCapability{
			id:         'policy-lint'
			extensions: ['.v', '.c', '.h', '.cu', '.cuh', '.sh', '.html', '.js', '.json', '.conf',
				'.env', '.md']
			roles:      ['any']
		},
	]
}

fn classify_file_role(rel string) string {
	if rel.starts_with('src/') {
		return 'src'
	}
	if rel.starts_with('kernels/') {
		return 'kernels'
	}
	if rel.starts_with('tests/') {
		return 'tests'
	}
	if rel.starts_with('scripts/') {
		return 'scripts'
	}
	if rel.starts_with('web/') {
		return 'web'
	}
	return 'other'
}

fn checker_matches_file(cap CheckerCapability, rel string, role string) bool {
	mut role_ok := false
	for r in cap.roles {
		if r == 'any' || r == role {
			role_ok = true
			break
		}
	}
	if !role_ok {
		return false
	}
	for ext in cap.extensions {
		if ext == '*' || rel.ends_with(ext) {
			return true
		}
	}
	return false
}

fn severity_rank(sev string) int {
	return if sev == 'error' { 0 } else { 1 }
}

// dedup_overlapping_findings collapses overlapping findings on the same (file, rule)
// interval in O(E log E) time while preserving distinct rules on identical lines.
fn dedup_overlapping_findings(input []ScanFinding) ([]ScanFinding, int) {
	if input.len <= 1 {
		return input.clone(), 0
	}
	mut sorted := input.clone()
	sorted.sort_with_compare(fn (a &ScanFinding, b &ScanFinding) int {
		if a.file < b.file {
			return -1
		}
		if a.file > b.file {
			return 1
		}
		if a.rule < b.rule {
			return -1
		}
		if a.rule > b.rule {
			return 1
		}
		if a.line != b.line {
			return a.line - b.line
		}
		ae := if a.end_line >= a.line { a.end_line } else { a.line }
		be := if b.end_line >= b.line { b.end_line } else { b.line }
		if ae != be {
			return ae - be
		}
		sr := severity_rank(a.severity) - severity_rank(b.severity)
		if sr != 0 {
			return sr
		}
		if a.detail < b.detail {
			return -1
		}
		if a.detail > b.detail {
			return 1
		}
		return 0
	})

	mut out := []ScanFinding{cap: sorted.len}
	mut removed := 0
	for item in sorted {
		mut cur := item
		if cur.end_line < cur.line {
			cur.end_line = cur.line
		}
		if out.len > 0 {
			prev_i := out.len - 1
			if out[prev_i].file == cur.file && out[prev_i].rule == cur.rule
				&& cur.line <= out[prev_i].end_line {
				if cur.end_line > out[prev_i].end_line {
					out[prev_i].end_line = cur.end_line
				}
				if severity_rank(cur.severity) < severity_rank(out[prev_i].severity) {
					out[prev_i].severity = cur.severity
					out[prev_i].detail = cur.detail
					out[prev_i].checker_id = cur.checker_id
				}
				removed++
				continue
			}
		}
		out << cur
	}
	return out, removed
}

fn parse_baseline_lines(source string, content string) []BaselineEntry {
	mut out := []BaselineEntry{}
	for idx, raw_line in content.split_into_lines() {
		trimmed := raw_line.trim_space()
		if trimmed.len == 0 || trimmed.starts_with('#') {
			continue
		}
		line_no := idx + 1
		if pipe := trimmed.index('|') {
			rule := trimmed[..pipe].trim_space()
			target := trimmed[pipe + 1..].trim_space()
			out << BaselineEntry{
				source: source
				line:   line_no
				raw:    trimmed
				rule:   rule
				target: target
			}
		} else if colon := trimmed.index(':') {
			left := trimmed[..colon].trim_space()
			right := trimmed[colon + 1..].trim_space()
			out << BaselineEntry{
				source: source
				line:   line_no
				raw:    trimmed
				rule:   left
				target: right
			}
		} else {
			out << BaselineEntry{
				source: source
				line:   line_no
				raw:    trimmed
				rule:   '*'
				target: trimmed
			}
		}
	}
	return out
}

fn baseline_entry_matches_finding(entry BaselineEntry, f ScanFinding) bool {
	er := entry.rule.to_lower()
	fr := f.rule.to_lower()
	fc := f.checker_id.to_lower()
	rule_match := er == '*' || er == fr || er == fc || fr.contains(er)
	if !rule_match {
		// Allow `file:line:rule` style where entry.rule is actually a file path.
		if entry.rule.contains('/') || entry.rule.contains('.') {
			if f.file != entry.rule && !f.file.ends_with('/' + entry.rule) {
				return false
			}
			parts := entry.target.split(':')
			if parts.len >= 2 {
				ln := parts[0].int()
				rr := parts[1].to_lower()
				line_ok := ln <= 0 || (ln >= f.line && ln <= if f.end_line >= f.line {
					f.end_line
				} else {
					f.line
				})
				return line_ok && (rr == '*' || rr == fr || rr == fc)
			}
			return parts[0].to_lower() == fr || parts[0].to_lower() == fc || parts[0].int() == f.line
		}
		return false
	}
	if entry.target.len == 0 || entry.target == '*' {
		return true
	}
	if entry.target.contains(':') {
		t_file := entry.target.all_before(':').trim_space()
		t_rest := entry.target.all_after(':').trim_space()
		if f.file == t_file || f.file.ends_with('/' + t_file) {
			t_line := t_rest.int()
			if t_line > 0 && t_line.str() == t_rest {
				return t_line >= f.line && t_line <= if f.end_line >= f.line {
					f.end_line
				} else {
					f.line
				}
			}
			return f.detail.contains(t_rest) || t_rest == f.rule
		}
	}
	return f.file == entry.target || f.file.ends_with('/' + entry.target)
		|| f.detail.contains(entry.target)
}

fn collect_struct_fields_from_stripped(stripped []u8, mut out map[string]bool) {
	mut cur_struct := ''
	mut brace_depth := 0
	mut struct_depth := -1
	for raw_line in stripped.bytestr().split_into_lines() {
		t := raw_line.trim_space()
		if t.len == 0 {
			continue
		}
		if brace_depth == 0 {
			mut rest := t
			if rest.starts_with('pub ') {
				rest = rest[4..].trim_space()
			}
			if rest.starts_with('struct ') {
				name := rest[7..].trim_space().all_before('{').all_before(' ').all_before('[').trim_space()
				if name.len > 0 && is_ident_start(name[0]) {
					cur_struct = name
					if rest.contains('{') {
						struct_depth = 1
					}
				}
			}
		} else if cur_struct.len > 0 && brace_depth == struct_depth {
			if !t.ends_with(':') && !t.starts_with('}') && !t.starts_with('@[') {
				tok := t.fields()
				if tok.len >= 2 && is_ident_start(tok[0][0]) {
					mut ok := true
					for ch in tok[0].bytes() {
						if !corpus.is_ident_char(ch) {
							ok = false
							break
						}
					}
					if ok {
						out['${cur_struct}.${tok[0]}'] = true
					}
				}
			}
		}
		for i := 0; i < t.len; i++ {
			if t[i] == `{` {
				brace_depth++
				if cur_struct.len > 0 && struct_depth < 0 {
					struct_depth = brace_depth
				}
			} else if t[i] == `}` && brace_depth > 0 {
				brace_depth--
				if struct_depth > 0 && brace_depth < struct_depth {
					struct_depth = -1
					cur_struct = ''
				}
			}
		}
	}
}

fn collect_inline_ignore_refs(rel string, content string, mut out []InlineIgnoreRef) {
	lines := content.split_into_lines()
	for idx, raw in lines {
		trimmed := raw.trim_space()
		stale, rule_info := is_stale_ignore_comment(trimmed)
		if stale || rule_info.len == 0 {
			continue
		}
		// Locate next non-empty code line.
		mut target_line := 0
		for j := idx + 1; j < lines.len; j++ {
			nt := lines[j].trim_space()
			if nt.len == 0 {
				continue
			}
			if !nt.starts_with('//') && nt != '}' {
				target_line = j + 1
			}
			break
		}
		if target_line > 0 {
			for part in rule_info.split(',') {
				r := part.trim_space()
				if r.len > 0 {
					out << InlineIgnoreRef{
						file: rel
						line: target_line
						rule: r
					}
				}
			}
		}
	}
}

// detect_unused_ignores_with_ns flags dead baseline entries and stale inline ignore
// directives without silently modifying or deleting any baseline file.
fn detect_unused_ignores_with_ns(entries []BaselineEntry, inline_refs []InlineIgnoreRef, active_findings []ScanFinding, struct_fields map[string]bool, file_idents map[string]map[string]bool, ns_files map[string]int, ns_loc map[string]int, has_ns bool) []UnusedIgnoreEntry {
	mut out := []UnusedIgnoreEntry{}
	for e in entries {
		// Validate namespace_size.baseline rows consistently with check_no_monoliths.sh / run_namespace_size.
		if has_ns && e.source.ends_with('namespace_size.baseline') {
			cols := e.raw.split('\t')
			if cols.len == 8 && cols[7] == ns_tool_version {
				ns_dir := cols[0]
				lf := ns_files[ns_dir] or { 0 }
				ll := ns_loc[ns_dir] or { 0 }
				if lf <= ns_max_files && ll <= ns_max_loc {
					out << UnusedIgnoreEntry{
						source: e.source
						line:   e.line
						entry:  e.raw
						reason: 'namespace ${ns_dir} (${lf} files, ${ll} LOC) is within ceiling ${ns_max_files}/${ns_max_loc}'
					}
				}
				continue
			}
		}
		// External anti-facade CHECK 11 / CHECK 12 baselines validate target existence in src/.
		if e.rule == 'CHECK 11' {
			if e.target !in struct_fields {
				out << UnusedIgnoreEntry{
					source: e.source
					line:   e.line
					entry:  e.raw
					reason: 'CHECK 11 baseline struct.field not found in src/'
				}
			}
			continue
		}
		if e.rule == 'CHECK 12' && e.target.contains(':') {
			rel := e.target.all_before(':').trim_space()
			fld := e.target.all_after(':').trim_space()
			mut found_fld := false
			if rel in file_idents {
				found_fld = fld in file_idents[rel]
			}
			if !found_fld {
				out << UnusedIgnoreEntry{
					source: e.source
					line:   e.line
					entry:  e.raw
					reason: 'CHECK 12 baseline target file/field not found in src/'
				}
			}
			continue
		}
		mut matched := false
		for f in active_findings {
			if f.rule == 'UNUSEDIGNORE' {
				continue
			}
			if baseline_entry_matches_finding(e, f) {
				matched = true
				break
			}
		}
		if !matched {
			out << UnusedIgnoreEntry{
				source: e.source
				line:   e.line
				entry:  e.raw
				reason: 'baseline entry matches 0 active findings'
			}
		}
	}
	for iref in inline_refs {
		mut matched := false
		want := iref.rule.to_lower()
		for f in active_findings {
			if f.file == iref.file && f.line == iref.line
				&& (f.rule.to_lower() == want || f.checker_id.to_lower() == want) {
				matched = true
				break
			}
		}
		if !matched {
			out << UnusedIgnoreEntry{
				source: iref.file
				line:   iref.line
				entry:  iref.rule
				reason: 'inline ignore directive matches 0 findings on next code line'
			}
		}
	}
	return out
}

fn discover_baseline_files(clean_root string, explicit []string) []string {
	mut out := []string{}
	mut seen := map[string]bool{}
	for p in explicit {
		full := if p.starts_with('/') { p } else { '${clean_root}/${p}' }
		if os.is_file(full) && full !in seen {
			seen[full] = true
			out << full
		}
	}
	scripts_dir := '${clean_root}/scripts'
	if os.is_dir(scripts_dir) {
		for f in corpus.walk_corpus(scripts_dir, corpus.default_skip_dirs()) {
			if f.ends_with('.baseline') && f !in seen {
				seen[f] = true
				out << f
			}
		}
	}
	out.sort()
	return out
}

fn add_checker_time(mut m map[string]i64, id string, dt i64) {
	m[id] = (m[id] or { 0 }) + dt
}

fn inc_checker_count(mut m map[string]int, id string, delta int) {
	m[id] = (m[id] or { 0 }) + delta
}

fn run_scan_all_collect(repo_root string, max_loc int, baseline_paths []string) (ScanAllReport, int) {
	t_all_start := time.sys_mono_now()
	clean_root := repo_root.trim_right('/')
	if !os.is_dir(clean_root) {
		eprintln('FATAL: repo directory not found: ${repo_root}')
		return ScanAllReport{}, 2
	}
	files := list_hygiene_files(clean_root, [])
	if files.len == 0 {
		eprintln('FATAL: no files found to scan under ${clean_root}')
		return ScanAllReport{}, 2
	}

	caps := scan_all_capabilities()
	mut cap_map := map[string]CheckerCapability{}
	for c in caps {
		cap_map[c.id] = c
	}
	src_dir := '${clean_root}/src'
	src_prefix := src_dir + '/'
	layer_map := arch_layer_map()
	internal_pkgs := arch_discover_internal_pkgs(src_dir, layer_map)
	ac := new_hashed_hygiene_matcher()
	ac_ref := &ac
	io_ac := new_blocking_io_ac()
	io_ac_ref := &io_ac

	worker_outs := corpus.parallel_map[ScanAllWorkerOut](files, fn [clean_root, src_prefix, internal_pkgs, ac_ref, io_ac_ref, cap_map, max_loc] (chunk []string) ScanAllWorkerOut {
		mut wo := ScanAllWorkerOut{}
		mut local_es := map[string]bool{}
		for rel in chunk {
			full := '${clean_root}/${rel}'
			if !os.is_file(full) {
				continue
			}
			wo.files_scanned++
			role := classify_file_role(rel)
			is_v := rel.ends_with('.v')
			is_test_v := rel.ends_with('_test.v')
			is_cu_test := role == 'tests' && os.base(rel).starts_with('test_') && rel.ends_with('.cu')

			match_hyg := checker_matches_file(cap_map['public-hygiene'], rel, role)
			match_mono := checker_matches_file(cap_map['monoliths'], rel, role)
			match_safe := checker_matches_file(cap_map['safety-lint'], rel, role)
			match_arch := !is_test_v && checker_matches_file(cap_map['arch-health'], rel, role)
			match_cov := checker_matches_file(cap_map['symbol-coverage'], rel, role)
			is_es_cli_v := is_v && !is_test_v && rel.starts_with('tools/es_cli/')
			is_conformance_v := is_v && !is_test_v && rel.starts_with('tools/conformance/')
			match_unw := (!is_test_v && checker_matches_file(cap_map['zero-unwired'], rel, role))
				|| is_es_cli_v || is_conformance_v
			match_pol := checker_matches_file(cap_map['policy-lint'], rel, role)

			// Filename-level hygiene checks before mapping bytes.
			if match_hyg {
				t0 := time.sys_mono_now()
				inc_checker_count(mut wo.checker_files, 'public-hygiene', 1)
				if has_internal_host_in_name(rel) {
					wo.findings << ScanFinding{
						rule:       'public-hygiene:internal-host-filename'
						file:       rel
						line:       1
						end_line:   1
						severity:   'error'
						detail:     'forbidden internal host in filename'
						checker_id: 'public-hygiene'
					}
					inc_checker_count(mut wo.checker_findings, 'public-hygiene', 1)
				} else if is_forbidden_dynamic_script(rel) {
					wo.findings << ScanFinding{
						rule:       'public-hygiene:dynamic-script'
						file:       rel
						line:       1
						end_line:   1
						severity:   'error'
						detail:     'forbidden dynamic script file'
						checker_id: 'public-hygiene'
					}
					inc_checker_count(mut wo.checker_findings, 'public-hygiene', 1)
				} else if rel.ends_with('.js') && !is_allowed_admin_js(rel) {
					wo.findings << ScanFinding{
						rule:       'public-hygiene:js-outside-web'
						file:       rel
						line:       1
						end_line:   1
						severity:   'error'
						detail:     'forbidden JS asset outside web/admin.js or web/admin/js/'
						checker_id: 'public-hygiene'
					}
					inc_checker_count(mut wo.checker_findings, 'public-hygiene', 1)
				}
				add_checker_time(mut wo.checker_ns, 'public-hygiene', time.sys_mono_now() - t0)
			}

			if !(match_hyg || match_mono || match_safe || match_arch || match_cov || match_unw
				|| match_pol) {
				continue
			}

			// Single mmap read shared across all matched checkers for this file.
			mut mf := corpus.open_mapped_file(full) or { continue }
			data := mf.bytes()
			is_bin := corpus.is_binary_buffer(data)

			if match_mono {
				t0 := time.sys_mono_now()
				inc_checker_count(mut wo.checker_files, 'monoliths', 1)
				loc := corpus.count_newlines_fast(data)
				if loc > max_loc {
					wo.findings << ScanFinding{
						rule:       'monolith'
						file:       rel
						line:       loc
						end_line:   loc
						severity:   'error'
						detail:     '${loc} LOC > max ${max_loc}'
						checker_id: 'monoliths'
					}
					inc_checker_count(mut wo.checker_findings, 'monoliths', 1)
				}
				add_checker_time(mut wo.checker_ns, 'monoliths', time.sys_mono_now() - t0)
			}

			if match_hyg && rel != 'scripts/check_public_hygiene.sh' && data.len > 0 && !is_bin {
				t0 := time.sys_mono_now()
				skip_ip := rel == 'src/multimodal/vision_test.v'
				matches := ac_ref.find_all(data)
				if matches.len > 0 {
					mut seen_main := map[int]bool{}
					mut seen_ip := map[int]bool{}
					for m in matches {
						ok, is_ip := validate_hygiene_match(data, m, skip_ip)
						if !ok {
							continue
						}
						lno, text := line_info_at(data, m.start)
						if is_ip {
							if lno !in seen_ip {
								seen_ip[lno] = true
								wo.findings << ScanFinding{
									rule:       'public-hygiene:ip'
									file:       rel
									line:       lno
									end_line:   lno
									severity:   'error'
									detail:     text
									checker_id: 'public-hygiene'
								}
								inc_checker_count(mut wo.checker_findings, 'public-hygiene', 1)
							}
						} else if lno !in seen_main {
							seen_main[lno] = true
							wo.findings << ScanFinding{
								rule:       'public-hygiene'
								file:       rel
								line:       lno
								end_line:   lno
								severity:   'error'
								detail:     text
								checker_id: 'public-hygiene'
							}
							inc_checker_count(mut wo.checker_findings, 'public-hygiene', 1)
						}
					}
				}
				if role == 'scripts' && rel.ends_with('.sh') {
					mut ihits := []InlineHit{}
					scan_inline_sh_buffer(rel, data, mut ihits)
					for ih in ihits {
						wo.findings << ScanFinding{
							rule:       'public-hygiene:no-inline-python'
							file:       rel
							line:       ih.line
							end_line:   ih.line
							severity:   'error'
							detail:     ih.text
							checker_id: 'public-hygiene'
						}
						inc_checker_count(mut wo.checker_findings, 'public-hygiene', 1)
					}
				}
				add_checker_time(mut wo.checker_ns, 'public-hygiene', time.sys_mono_now() - t0)
			}

			mut text_content := ''
			if (match_safe || match_pol) && !is_bin {
				text_content = data.bytestr()
			}
			if match_safe && !is_bin {
				t0 := time.sys_mono_now()
				inc_checker_count(mut wo.checker_files, 'safety-lint', 1)
				collect_inline_ignore_refs(rel, text_content, mut wo.inline_ignores)
				for sf in scan_safety_source_with_ac(rel, text_content, io_ac_ref) {
					wo.findings << ScanFinding{
						rule:       sf.code
						file:       sf.rel
						line:       sf.line
						end_line:   sf.line
						severity:   'error'
						detail:     sf.detail
						checker_id: 'safety-lint'
					}
					inc_checker_count(mut wo.checker_findings, 'safety-lint', 1)
				}
				add_checker_time(mut wo.checker_ns, 'safety-lint', time.sys_mono_now() - t0)
			}
			if match_pol && !is_bin {
				t0 := time.sys_mono_now()
				inc_checker_count(mut wo.checker_files, 'policy-lint', 1)
				mut pol_hits := []SafetyFinding{}
				pol_hits << scan_disallowed_methods(rel, text_content)
				pol_hits << scan_placeholders(rel, text_content)
				if rel.ends_with('.v') || rel.ends_with('.json') || rel.ends_with('.conf')
					|| rel.ends_with('.env') || rel.ends_with('.sh') {
					pol_hits << scan_egress_allowlist(rel, text_content)
				}
				if rel.ends_with('.sh') {
					pol_hits << scan_sh_hidden_pipe_exit(rel, text_content)
				}
				for pf in pol_hits {
					wo.findings << ScanFinding{
						rule:       pf.code
						file:       pf.rel
						line:       pf.line
						end_line:   pf.line
						severity:   'error'
						detail:     pf.detail
						checker_id: 'policy-lint'
					}
					inc_checker_count(mut wo.checker_findings, 'policy-lint', 1)
				}
				add_checker_time(mut wo.checker_ns, 'policy-lint', time.sys_mono_now() - t0)
			}

			if match_arch && !is_bin {
				t0 := time.sys_mono_now()
				inc_checker_count(mut wo.checker_files, 'arch-health', 1)
				src_rel := if rel.starts_with('src/') { rel[4..] } else { rel }
				wo.arch_facts << arch_scan_bytes(data, src_rel, internal_pkgs)
				add_checker_time(mut wo.checker_ns, 'arch-health', time.sys_mono_now() - t0)
			}

			// Strip V code bytes ONCE for symbol-coverage + zero-unwired + CHECK 11/12 baseline checks.
			mut v_stripped := []u8{}
			need_v_strip := is_v && !is_bin && ((match_cov && role == 'src') || match_unw)
			if need_v_strip {
				v_stripped = strip_to_code_bytes(data, .lang_v)
			}

			if match_cov && !is_bin {
				t0 := time.sys_mono_now()
				if role == 'src' && is_v {
					inc_checker_count(mut wo.checker_files, 'symbol-coverage', 1)
					if is_test_v {
						extract_idents_into(v_stripped, mut wo.test_idents)
					} else {
						src_rel := if rel.starts_with('src/') { rel[4..] } else { rel }
						extract_v_pub_fns_from_buf(src_rel, data, mut wo.pub_fns)
					}
				} else if is_cu_test && rel.starts_with('tests/cuda/') {
					inc_checker_count(mut wo.checker_files, 'symbol-coverage', 1)
					cu_stripped := strip_to_code_bytes(data, .lang_c)
					if has_cu_assert_pattern(cu_stripped) {
						extract_es_calls_in_slice(cu_stripped, mut local_es, mut wo.cuda_covered_es)
					} else {
						wo.cuda_no_assert << rel
					}
				}
				add_checker_time(mut wo.checker_ns, 'symbol-coverage', time.sys_mono_now() - t0)
			}

			if match_unw && !is_bin {
				t0 := time.sys_mono_now()
				inc_checker_count(mut wo.checker_files, 'zero-unwired', 1)
				if is_es_cli_v {
					scan_v_bytes_facts_ex(full, v_stripped, '${clean_root}/tools/es_cli/',
						'es_cli', true, mut wo.unwired_facts)
				} else if is_conformance_v {
					scan_v_bytes_facts_ex(full, v_stripped, '${clean_root}/tools/conformance/',
						'conformance', true, mut wo.unwired_facts)
				} else {
					scan_v_bytes_facts(full, v_stripped, src_prefix, mut wo.unwired_facts)
				}
				collect_struct_fields_from_stripped(v_stripped, mut wo.struct_fields_exist)
				mut id_set := map[string]bool{}
				extract_idents_into(v_stripped, mut id_set)
				wo.file_idents[rel] = id_set
				add_checker_time(mut wo.checker_ns, 'zero-unwired', time.sys_mono_now() - t0)
			} else if is_v && is_test_v && role == 'src' {
				src_rel := if rel.starts_with('src/') { rel[4..] } else { rel }
				if idx := src_rel.index('/') {
					wo.mod_has_test[src_rel[..idx]] = true
				}
			}
			mf.close()
		}
		return wo
	})

	// Merge worker outputs.
	mut total_files := 0
	mut raw_findings := []ScanFinding{}
	mut inline_refs := []InlineIgnoreRef{}
	mut arch_facts := []ArchFileFacts{}
	mut pub_fns := []VPubFnEntry{}
	mut test_idents := map[string]bool{}
	mut cuda_covered := map[string]bool{}
	mut cuda_no_assert := []string{}
	mut g := RepoScanFacts{}
	mut mod_has_test := map[string]bool{}
	mut struct_fields := map[string]bool{}
	mut file_idents := map[string]map[string]bool{}
	mut chk_ns := map[string]i64{}
	mut chk_files := map[string]int{}
	mut chk_findings := map[string]int{}

	for wo in worker_outs {
		total_files += wo.files_scanned
		raw_findings << wo.findings
		inline_refs << wo.inline_ignores
		arch_facts << wo.arch_facts
		pub_fns << wo.pub_fns
		for k, _ in wo.test_idents {
			test_idents[k] = true
		}
		for s in wo.cuda_covered_es {
			cuda_covered[s] = true
		}
		cuda_no_assert << wo.cuda_no_assert
		for k, _ in wo.mod_has_test {
			mod_has_test[k] = true
		}
		for k, _ in wo.struct_fields_exist {
			struct_fields[k] = true
		}
		for k, v in wo.file_idents {
			file_idents[k] = v.clone()
		}
		for k, v in wo.checker_ns {
			add_checker_time(mut chk_ns, k, v)
		}
		for k, v in wo.checker_files {
			inc_checker_count(mut chk_files, k, v)
		}
		for k, v in wo.checker_findings {
			inc_checker_count(mut chk_findings, k, v)
		}
		// Merge RepoScanFacts.
		wf := wo.unwired_facts
		for k, _ in wf.mod_imports {
			g.mod_imports[k] = true
		}
		for k, v in wf.import_alias {
			g.import_alias[k] = v
		}
		for k, v in wf.short_import_alias {
			if k !in g.short_import_alias {
				g.short_import_alias[k] = v
			} else if g.short_import_alias[k] != v {
				g.short_import_alias[k] = '__AMBIG__'
			}
		}
		g.type_aliases << wf.type_aliases
		g.ifaces << wf.ifaces
		for k, v in wf.struct_field_type {
			if k !in g.struct_field_type {
				g.struct_field_type[k] = v
			} else if g.struct_field_type[k] != v {
				g.struct_field_type[k] = '__AMBIG__'
			}
		}
		g.defs << wf.defs
		for k, _ in wf.recv_has_m {
			g.recv_has_m[k] = true
		}
		for k, v in wf.fn_ret {
			g.fn_ret[k] = v
		}
		for k, v in wf.var_type {
			g.var_type[k] = v
		}
		for k, v in wf.var_ret_call {
			g.var_ret_call[k] = v
		}
		for k, v in wf.var_alias {
			g.var_alias[k] = v
		}
		g.mcalls << wf.mcalls
		g.fcalls << wf.fcalls
		for k, _ in wf.mod_refs {
			g.mod_refs[k] = true
		}
		for tok, mods in wf.struct_ref_mods {
			mut dst := g.struct_ref_mods[tok] or { []string{} }
			for m in mods {
				if m !in dst {
					dst << m
				}
			}
			g.struct_ref_mods[tok] = dst
		}
		g.mod_qual_refs << wf.mod_qual_refs
		for k, _ in wf.prod_calls {
			g.prod_calls[k] = true
		}
		for k, _ in wf.direct_c_es {
			g.direct_c_es[k] = true
		}
		for k, _ in wf.cfg_reads {
			g.cfg_reads[k] = true
		}
		g.fork_hits << wf.fork_hits
		g.empty_disp << wf.empty_disp
		g.kv_puts << wf.kv_puts
		if wf.kv_gets {
			g.kv_gets = true
		}
	}

	// Finalize arch-health cross-module analysis.
	t_arch := time.sys_mono_now()
	mut mod_set := map[string]bool{}
	mut edge_set := map[string]map[string]bool{}
	for fact in arch_facts {
		mod_set[fact.mod_name] = true
		if fact.loc > arch_max_file_loc || fact.internal_imports.len > arch_max_fan_out {
			raw_findings << ScanFinding{
				rule:       'arch-god-file'
				file:       'src/${fact.rel}'
				line:       1
				end_line:   1
				severity:   'warn'
				detail:     '${fact.loc} LOC, fan-out=${fact.internal_imports.len}'
				checker_id: 'arch-health'
			}
			inc_checker_count(mut chk_findings, 'arch-health', 1)
		}
		for imp in fact.internal_imports {
			mod_set[imp] = true
			if fact.mod_name !in edge_set {
				edge_set[fact.mod_name] = map[string]bool{}
			}
			edge_set[fact.mod_name][imp] = true
		}
	}
	mut arch_nodes := mod_set.keys()
	arch_nodes.sort()
	mut arch_adj := map[string][]string{}
	for u in arch_nodes {
		mut targets := []string{}
		if u in edge_set {
			targets = edge_set[u].keys()
			targets.sort()
		}
		arch_adj[u] = targets
		u_has := u in layer_map
		u_layer := if u_has { layer_map[u] } else { -1 }
		for v in targets {
			v_has := v in layer_map
			v_layer := if v_has { layer_map[v] } else { -1 }
			if (u_has && u_layer == 0) || (u_has && v_has && u_layer < v_layer) {
				raw_findings << ScanFinding{
					rule:       'arch-layer'
					file:       'src/${u}'
					line:       1
					end_line:   1
					severity:   'warn'
					detail:     '${u} (L${u_layer}) -> ${v} (L${v_layer})'
					checker_id: 'arch-health'
				}
				inc_checker_count(mut chk_findings, 'arch-health', 1)
			}
		}
	}
	for cyc in arch_detect_cycles(arch_nodes, arch_adj) {
		raw_findings << ScanFinding{
			rule:       'arch-cycle'
			file:       'src/${cyc[0]}'
			line:       1
			end_line:   1
			severity:   'error'
			detail:     cyc.join(' -> ')
			checker_id: 'arch-health'
		}
		inc_checker_count(mut chk_findings, 'arch-health', 1)
	}
	add_checker_time(mut chk_ns, 'arch-health', time.sys_mono_now() - t_arch)

	// Finalize symbol-coverage.
	t_cov := time.sys_mono_now()
	header_file := '${clean_root}/kernels/include/es_kernels.h'
	header_dir := '${clean_root}/kernels/include/es_kernels'
	has_headers := os.is_file(header_file) || os.is_dir(header_dir)
	mut seen_pub := map[string]bool{}
	for e in pub_fns {
		k := '${e.dir}\t${e.rel}\t${e.fn_name}'
		if k in seen_pub {
			continue
		}
		seen_pub[k] = true
		if e.fn_name !in test_idents {
			raw_findings << ScanFinding{
				rule:       'symbol-coverage:v'
				file:       'src/${e.rel}'
				line:       1
				end_line:   1
				severity:   'error'
				detail:     'uncovered pub fn ${e.fn_name}'
				checker_id: 'symbol-coverage'
			}
			inc_checker_count(mut chk_findings, 'symbol-coverage', 1)
		}
	}
	if has_headers {
		cuda_exports := extract_cuda_exports_from_headers(header_file)
		for sym in cuda_exports {
			if sym !in cuda_covered {
				raw_findings << ScanFinding{
					rule:       'symbol-coverage:cuda'
					file:       'kernels/include/es_kernels'
					line:       1
					end_line:   1
					severity:   'error'
					detail:     'uncovered CUDA kernel ${sym}'
					checker_id: 'symbol-coverage'
				}
				inc_checker_count(mut chk_findings, 'symbol-coverage', 1)
			}
		}
	}
	for nf in cuda_no_assert {
		raw_findings << ScanFinding{
			rule:       'symbol-coverage:no-assert'
			file:       nf
			line:       1
			end_line:   1
			severity:   'error'
			detail:     'CUDA test file lacks recognized assertion'
			checker_id: 'symbol-coverage'
		}
		inc_checker_count(mut chk_findings, 'symbol-coverage', 1)
	}
	add_checker_time(mut chk_ns, 'symbol-coverage', time.sys_mono_now() - t_cov)

	// Finalize zero-unwired.
	t_unw := time.sys_mono_now()
	cfg_file := '${clean_root}/src/config/runtime_config.v'
	cuda_dir := '${clean_root}/kernels/cuda'
	if os.is_dir(src_dir) {
		ffi_fns, es_to_ffi := scan_ffi_files(src_dir)
		mut ffi_live := map[string]bool{}
		for ff in ffi_fns {
			if ff.name in g.prod_calls {
				ffi_live[ff.name] = true
			} else {
				raw_findings << ScanFinding{
					rule:       'zero-unwired:ffi'
					file:       ff.loc
					line:       1
					end_line:   1
					severity:   'error'
					detail:     'unwired FFI pub fn ${ff.name}'
					checker_id: 'zero-unwired'
				}
				inc_checker_count(mut chk_findings, 'zero-unwired', 1)
			}
		}
		if has_headers && os.is_dir(cuda_dir) {
			cuda_exports := extract_cuda_exports_from_headers(header_file)
			cu_internal_calls, managed_hits := scan_cu_internal_and_managed(cuda_dir)
			for mh in managed_hits {
				raw_findings << ScanFinding{
					rule:       'zero-unwired:managed-alloc'
					file:       mh
					line:       1
					end_line:   1
					severity:   'error'
					detail:     'cudaMallocManaged found in kernels/cuda/'
					checker_id: 'zero-unwired'
				}
				inc_checker_count(mut chk_findings, 'zero-unwired', 1)
			}
			for sym in cuda_exports {
				mut wired := sym in g.direct_c_es || sym in cu_internal_calls
				if !wired && sym in es_to_ffi {
					for fn_name in es_to_ffi[sym] {
						if fn_name in ffi_live {
							wired = true
							break
						}
					}
				}
				if !wired {
					raw_findings << ScanFinding{
						rule:       'zero-unwired:cuda'
						file:       'kernels/include/es_kernels'
						line:       1
						end_line:   1
						severity:   'error'
						detail:     'unwired CUDA export ${sym}'
						checker_id: 'zero-unwired'
					}
					inc_checker_count(mut chk_findings, 'zero-unwired', 1)
				}
			}
		}
		if os.is_file(cfg_file) {
			cfg_fields, cfg_helper_reads := scan_runtime_config(cfg_file, g.prod_calls)
			for fld in cfg_fields {
				if fld !in cfg_helper_reads && fld !in g.cfg_reads {
					raw_findings << ScanFinding{
						rule:       'zero-unwired:cfg'
						file:       'src/config/runtime_config.v'
						line:       1
						end_line:   1
						severity:   'error'
						detail:     'unwired RuntimeConfig field ${fld}'
						checker_id: 'zero-unwired'
					}
					inc_checker_count(mut chk_findings, 'zero-unwired', 1)
				}
			}
		}
		for ep in extract_model_entrypoints_fast(src_dir) {
			if ep.name !in g.prod_calls {
				raw_findings << ScanFinding{
					rule:       'zero-unwired:model'
					file:       ep.loc
					line:       1
					end_line:   1
					severity:   'error'
					detail:     'unwired model entrypoint ${ep.name}'
					checker_id: 'zero-unwired'
				}
				inc_checker_count(mut chk_findings, 'zero-unwired', 1)
			}
		}
		for row in resolve_repo_pub_fn_unwired(&g) {
			parts := row.split('\t')
			loc := if parts.len >= 3 { parts[2] } else { 'src/' }
			name := if parts.len >= 2 { parts[1] } else { row }
			raw_findings << ScanFinding{
				rule:       'zero-unwired:repo'
				file:       loc
				line:       1
				end_line:   1
				severity:   'error'
				detail:     'unwired pub fn ${name}'
				checker_id: 'zero-unwired'
			}
			inc_checker_count(mut chk_findings, 'zero-unwired', 1)
		}
		for fh in g.fork_hits {
			raw_findings << ScanFinding{
				rule:       'zero-unwired:fork'
				file:       fh
				line:       1
				end_line:   1
				severity:   'error'
				detail:     'raw C.fork() in production src/'
				checker_id: 'zero-unwired'
			}
			inc_checker_count(mut chk_findings, 'zero-unwired', 1)
		}
		for ed in g.empty_disp {
			raw_findings << ScanFinding{
				rule:       'zero-unwired:empty-disp'
				file:       ed
				line:       1
				end_line:   1
				severity:   'error'
				detail:     'empty-struct no-op dispatcher call in production src/'
				checker_id: 'zero-unwired'
			}
			inc_checker_count(mut chk_findings, 'zero-unwired', 1)
		}
		if g.kv_puts.len > 0 && !g.kv_gets {
			raw_findings << ScanFinding{
				rule:       'zero-unwired:kv-orphan'
				file:       'src/'
				line:       1
				end_line:   1
				severity:   'error'
				detail:     'HostKvStreamPool.put_page called without get_page* reader'
				checker_id: 'zero-unwired'
			}
			inc_checker_count(mut chk_findings, 'zero-unwired', 1)
		}
	}
	add_checker_time(mut chk_ns, 'zero-unwired', time.sys_mono_now() - t_unw)

	// Deduplicate overlapping findings in O(E log E).
	raw_count := raw_findings.len
	mut deduped, overlap_removed := dedup_overlapping_findings(raw_findings)

	// Detect UNUSEDIGNORE dead baseline entries and stale inline ignore directives.
	t_ig := time.sys_mono_now()
	baseline_files := discover_baseline_files(clean_root, baseline_paths)
	mut all_baseline_entries := []BaselineEntry{}
	prefix := clean_root + '/'
	for bf in baseline_files {
		raw_b := os.read_file(bf) or { continue }
		rel_b := if bf.starts_with(prefix) { bf[prefix.len..] } else { bf }
		all_baseline_entries << parse_baseline_lines(rel_b, raw_b)
	}
	mut ns_files := map[string]int{}
	mut ns_loc := map[string]int{}
	mut has_ns := false
	for bf in baseline_files {
		if bf.ends_with('namespace_size.baseline') {
			if nf, nl, _, _ := collect_namespace_size_stats(clean_root) {
				ns_files = nf.clone()
				ns_loc = nl.clone()
				has_ns = true
			}
			break
		}
	}
	unused_ignores := detect_unused_ignores_with_ns(all_baseline_entries, inline_refs, deduped,
		struct_fields, file_idents, ns_files, ns_loc, has_ns)
	for ui in unused_ignores {
		deduped << ScanFinding{
			rule:       'UNUSEDIGNORE'
			file:       ui.source
			line:       ui.line
			end_line:   ui.line
			severity:   'error'
			detail:     '${ui.entry} (${ui.reason})'
			checker_id: 'unused-ignore'
		}
	}
	add_checker_time(mut chk_ns, 'unused-ignore', time.sys_mono_now() - t_ig)
	chk_files['unused-ignore'] = baseline_files.len + inline_refs.len
	chk_findings['unused-ignore'] = unused_ignores.len

	mut error_count := 0
	for f in deduped {
		if f.severity == 'error' {
			error_count++
		}
	}
	mut profiles := []CheckerProfile{}
	mut dispositions := []HookDisposition{}
	mut all_ids := []string{}
	for c in caps {
		all_ids << c.id
	}
	all_ids << 'unused-ignore'
	for cid in all_ids {
		fc := chk_findings[cid] or { 0 }
		mut cstatus := 'pass'
		if fc > 0 {
			cstatus = 'warn'
			for f in deduped {
				if f.checker_id == cid && f.severity == 'error' {
					cstatus = 'fail'
					break
				}
			}
		}
		profiles << CheckerProfile{
			id:           cid
			files_seen:   chk_files[cid] or { 0 }
			findings_raw: fc
			elapsed_ms:   f64(chk_ns[cid] or { 0 }) / 1e6
			status:       cstatus
		}
		dispositions << disposition_for_status(cid, cstatus, fc, '')
	}
	total_ms := f64(time.sys_mono_now() - t_all_start) / 1e6
	status := if error_count > 0 { 'fail' } else { 'pass' }
	rep := ScanAllReport{
		repo_root:           clean_root
		files_scanned:       total_files
		total_elapsed_ms:    total_ms
		raw_findings:        raw_count
		deduped_findings:    deduped.len
		overlap_removed:     overlap_removed
		unused_ignore_count: unused_ignores.len
		status:              status
		checkers:            profiles
		dispositions:        dispositions
		findings:            deduped
		unused_ignores:      unused_ignores
	}
	return rep, if error_count > 0 { 1 } else { 0 }
}

fn format_scan_all_json(rep ScanAllReport) string {
	mut chk_parts := []string{cap: rep.checkers.len}
	for c in rep.checkers {
		chk_parts << '{"id":"${arch_json_escape(c.id)}","files_seen":${c.files_seen},"findings_raw":${c.findings_raw},"elapsed_ms":${c.elapsed_ms:.3f},"status":"${arch_json_escape(c.status)}"}'
	}
	mut d_parts := []string{cap: rep.dispositions.len}
	for d in rep.dispositions {
		d_parts << format_hook_disposition_json(d)
	}
	mut f_parts := []string{cap: rep.findings.len}
	for f in rep.findings {
		f_parts << '{"rule":"${arch_json_escape(f.rule)}","file":"${arch_json_escape(f.file)}","line":${f.line},"end_line":${f.end_line},"severity":"${arch_json_escape(f.severity)}","checker_id":"${arch_json_escape(f.checker_id)}","detail":"${arch_json_escape(f.detail)}"}'
	}
	mut u_parts := []string{cap: rep.unused_ignores.len}
	for u in rep.unused_ignores {
		u_parts << '{"source":"${arch_json_escape(u.source)}","line":${u.line},"entry":"${arch_json_escape(u.entry)}","reason":"${arch_json_escape(u.reason)}"}'
	}
	return '{"repo_root":"${arch_json_escape(rep.repo_root)}","files_scanned":${rep.files_scanned},"total_elapsed_ms":${rep.total_elapsed_ms:.3f},"raw_findings":${rep.raw_findings},"deduped_findings":${rep.deduped_findings},"overlap_removed":${rep.overlap_removed},"unused_ignore_count":${rep.unused_ignore_count},"status":"${arch_json_escape(rep.status)}","checkers":[${chk_parts.join(',')}],"dispositions":[${d_parts.join(',')}],"findings":[${f_parts.join(',')}],"unused_ignores":[${u_parts.join(',')}]}'
}

fn run_scan_all(repo_root string, profile_json bool, max_loc int, baseline_paths []string) int {
	rep, rc := run_scan_all_collect(repo_root, max_loc, baseline_paths)
	if rc == 2 {
		return 2
	}
	if profile_json {
		println(format_scan_all_json(rep))
		return rc
	}
	println('=== scan-all (${rep.files_scanned} files, ${rep.total_elapsed_ms:.2f} ms) ===')
	for c in rep.checkers {
		println('  [${c.status.to_upper()}] ${c.id}: files=${c.files_seen} raw=${c.findings_raw} elapsed_ms=${c.elapsed_ms:.3f}')
	}
	for u in rep.unused_ignores {
		eprintln('FAIL [UNUSEDIGNORE] ${u.source}:${u.line}: ${u.entry} (${u.reason})')
	}
	for f in rep.findings {
		if f.rule == 'UNUSEDIGNORE' {
			continue
		}
		if f.severity == 'error' {
			eprintln('FAIL [${f.rule}] ${f.file}:${f.line}: ${f.detail}')
		} else {
			println('WARN [${f.rule}] ${f.file}:${f.line}: ${f.detail}')
		}
	}
	println('VERDICT: ${rep.status.to_upper()} (raw=${rep.raw_findings} deduped=${rep.deduped_findings} overlap_removed=${rep.overlap_removed} unused_ignores=${rep.unused_ignore_count})')
	return rc
}
