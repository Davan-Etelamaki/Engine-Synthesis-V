module main

import os

struct HygieneHit {
	is_ip bool
	file  string
	line  int
	text  string
}

struct InlineHit {
	file string
	line int
	text string
}

struct HygieneWorkerOut {
mut:
	content_hits []HygieneHit
	inline_hits  []InlineHit
}

fn build_hygiene_patterns() []string {
	return [
		'/' + 'home/',
		'/' + 'Users/',
		'/data/' + 'Repos/',
		'/data/reference-' + 'repos',
		'/tmp/audit' + '50',
		'models/' + 'exl3/',
		'3.' + '05bpw',
		'NemoChonk-' + 'Nano-EXL3',
		'qwen3-' + '0.6b-testbed',
		'dot' + '26',
		'/mnt/' + 'windows',
		'.ssh/' + 'id_rsa',
		'.ssh/' + 'id_ed25519',
		'.ssh/' + 'id_ecdsa',
		'.ts.' + 'net',
		'@' + 'gmail.com',
		'@' + 'yahoo.com',
		'@' + 'outlook.com',
		'@' + 'hotmail.com',
		'@' + 'team.local',
		'@' + 'engine.local',
		'@' + 'engine-synthesis.local',
		'@' + 'engine-synthesis-v.local',
		'100' + '.',
		'192.' + '168.',
	]
}

fn is_home_user_char(c u8) bool {
	return is_alnum(c) || c == `.` || c == `_` || c == `-`
}

fn is_email_local_char(c u8) bool {
	return is_alnum(c) || c == `.` || c == `_` || c == `%` || c == `+` || c == `-`
}

fn is_host_char(c u8) bool {
	return is_alnum(c) || c == `-`
}

fn has_internal_host_in_name(name string) bool {
	needle := 'dot' + '26'
	mut pos := 0
	for {
		idx := name.index_after_(needle, pos)
		if idx < 0 {
			return false
		}
		left_ok := idx == 0 || !is_alnum(name[idx - 1])
		right_i := idx + needle.len
		right_ok := right_i >= name.len || !is_alnum(name[right_i])
		if left_ok && right_ok {
			return true
		}
		pos = idx + 1
	}
	return false
}

fn is_forbidden_dynamic_script(rel string) bool {
	exts := ['.py', '.pyw', '.rb', '.pl', '.pm', '.lua', '.php', '.mjs', '.cjs']
	for e in exts {
		if rel.ends_with(e) {
			return true
		}
	}
	return false
}

fn parse_uint_digits(data []u8, pos int) (int, int) {
	mut i := pos
	mut val := 0
	for i < data.len && is_digit(data[i]) {
		val = val * 10 + int(data[i] - `0`)
		i++
		if i - pos > 6 {
			break
		}
	}
	return val, i - pos
}

fn validate_hygiene_match(data []u8, m AcMatch, skip_ip bool) (bool, bool) {
	n := data.len
	s := m.start
	e := m.end
	match m.pat_idx {
		0, 1 {
			// home dir pattern
			mut i := e
			for i < n && is_home_user_char(data[i]) {
				i++
			}
			return i > e && i < n && data[i] == `/`, false
		}
		2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13 {
			return true, false
		}
		9 {
			// internal host token with non-alnum boundaries
			left_ok := s == 0 || !is_alnum(data[s - 1])
			right_ok := e >= n || !is_alnum(data[e])
			return left_ok && right_ok, false
		}
		14 {
			// [a-zA-Z0-9-]+\.ts\.net([^a-zA-Z0-9_]|$)
			left_ok := s > 0 && is_host_char(data[s - 1])
			right_ok := e >= n || !is_ident_char(data[e])
			return left_ok && right_ok, false
		}
		15, 16, 17, 18, 19, 20, 21, 22 {
			// email local part before @domain
			return s > 0 && is_email_local_char(data[s - 1]), false
		}
		23 {
			// CGNAT private range
			if skip_ip {
				return false, true
			}
			if s > 0 && is_ident_char(data[s - 1]) {
				return false, true
			}
			o2, d2 := parse_uint_digits(data, e)
			if d2 == 0 || o2 < 64 || o2 > 127 {
				return false, true
			}
			mut p := e + d2
			if p >= n || data[p] != `.` {
				return false, true
			}
			p++
			_, d3 := parse_uint_digits(data, p)
			if d3 == 0 {
				return false, true
			}
			p += d3
			if p >= n || data[p] != `.` {
				return false, true
			}
			p++
			_, d4 := parse_uint_digits(data, p)
			if d4 == 0 {
				return false, true
			}
			p += d4
			if p < n && is_ident_char(data[p]) {
				return false, true
			}
			return true, true
		}
		24 {
			// RFC1918 LAN range
			if skip_ip {
				return false, true
			}
			if s > 0 && is_ident_char(data[s - 1]) {
				return false, true
			}
			_, d3 := parse_uint_digits(data, e)
			if d3 == 0 {
				return false, true
			}
			mut p := e + d3
			if p >= n || data[p] != `.` {
				return false, true
			}
			p++
			_, d4 := parse_uint_digits(data, p)
			if d4 == 0 {
				return false, true
			}
			p += d4
			if p < n && is_ident_char(data[p]) {
				return false, true
			}
			return true, true
		}
		else {
			return false, false
		}
	}
}

fn line_info_at(data []u8, offset int) (int, string) {
	mut lno := 1
	mut line_start := 0
	for i := 0; i < offset && i < data.len; i++ {
		if data[i] == `\n` {
			lno++
			line_start = i + 1
		}
	}
	mut line_end := offset
	for line_end < data.len && data[line_end] != `\n` {
		line_end++
	}
	if line_end > line_start && data[line_end - 1] == `\r` {
		line_end--
	}
	return lno, data[line_start..line_end].bytestr()
}

fn is_inline_interp_boundary(c u8) bool {
	return c == `;` || c == `&` || c == `|` || c == u8(96) || c == `(` || c == `$`
		|| c == ` ` || c == `\t` || c == `"` || c == `'`
}

fn match_inline_interp_line(line string) bool {
	s := line.trim_space()
	if s.len == 0 || s.starts_with('#') {
		return false
	}
	// Strip inline comment preceded by blank
	mut code := line
	for i := 1; i < code.len; i++ {
		if code[i] == `#` && (code[i - 1] == ` ` || code[i - 1] == `\t`) {
			code = code[..i]
			break
		}
	}
	trimmed := code.trim_space()
	// Skip echo/printf/skip "literal without backtick or $"
	for kw in ['echo', 'printf', 'skip'] {
		if trimmed.starts_with(kw) && trimmed.len > kw.len
			&& (trimmed[kw.len] == ` ` || trimmed[kw.len] == `\t`) {
			rest := trimmed[kw.len..].trim_space()
			if rest.len >= 2 && rest[0] == `"` && rest[rest.len - 1] == `"` {
				inner := rest[1..rest.len - 1]
				if !inner.contains('"') && !inner.contains('`') && !inner.contains('$') {
					return false
				}
			}
		}
	}
	tokens := ['python3', 'python', 'node', 'perl', 'ruby']
	for tok in tokens {
		mut pos := 0
		for {
			idx := code.index_after_(tok, pos)
			if idx < 0 {
				break
			}
			left_ok := idx == 0 || is_inline_interp_boundary(code[idx - 1])
			after := idx + tok.len
			mut right_ok := false
			if tok == 'python3' {
				right_ok = after == code.len || is_space(code[after])
			} else {
				right_ok = after < code.len && is_space(code[after])
			}
			if left_ok && right_ok {
				return true
			}
			pos = idx + 1
		}
	}
	return false
}

fn scan_inline_sh_buffer(rel string, data []u8, mut out []InlineHit) {
	mut lno := 1
	mut start := 0
	for i := 0; i <= data.len; i++ {
		if i == data.len || data[i] == `\n` {
			mut end := i
			if end > start && data[end - 1] == `\r` {
				end--
			}
			line := data[start..end].bytestr()
			if match_inline_interp_line(line) {
				out << InlineHit{
					file: rel
					line: lno
					text: line
				}
			}
			lno++
			start = i + 1
		}
	}
}

fn eval_inline_baseline(baseline_path string, hits []InlineHit) int {
	if !os.is_file(baseline_path) {
		for h in hits {
			eprintln('FAIL [public-hygiene:no-inline-python] ${h.file}:${h.line}: ${h.text}')
		}
		return if hits.len > 0 { 1 } else { 0 }
	}
	content := os.read_file(baseline_path) or {
		eprintln('FAIL [public-hygiene:no-inline-python-baseline] cannot read ${baseline_path}')
		return 1
	}
	mut base_cnt := map[string]int{}
	mut bad := 0
	for raw in content.split_into_lines() {
		mut bl := raw
		if idx := bl.index('#') {
			bl = bl[..idx]
		}
		bl = bl.trim_space()
		if bl.len == 0 {
			continue
		}
		colon := bl.index(':') or {
			eprintln('FAIL [public-hygiene:no-inline-python-baseline] invalid entry (expected file:count): ${bl}')
			bad++
			continue
		}
		f := bl[..colon]
		c_str := bl[colon + 1..]
		c := c_str.int()
		if f.len == 0 || c <= 0 {
			eprintln('FAIL [public-hygiene:no-inline-python-baseline] invalid count in entry (expected file:count): ${bl}')
			bad++
			continue
		}
		base_cnt[f] = c
	}
	mut cur_cnt := map[string]int{}
	mut cur_lines := map[string][]string{}
	for h in hits {
		cur_cnt[h.file] = cur_cnt[h.file] + 1
		cur_lines[h.file] << 'FAIL [public-hygiene:no-inline-python] ${h.file}:${h.line}: ${h.text}'
	}
	for k, cnt in cur_cnt {
		if k !in base_cnt {
			for l in cur_lines[k] {
				eprintln(l)
			}
			bad++
		} else if cnt > base_cnt[k] {
			eprintln('FAIL [public-hygiene:no-inline-python-regressed] ${k} has ${cnt} hit(s) > baseline ${base_cnt[k]}')
			for l in cur_lines[k] {
				eprintln(l)
			}
			bad++
		} else if cnt < base_cnt[k] {
			eprintln('FAIL [public-hygiene:no-inline-python-stale] ${k} has ${cnt} hit(s) < baseline ${base_cnt[k]}; shrink scripts/legacy_py_debt.baseline')
			bad++
		}
	}
	for k, _ in base_cnt {
		if k !in cur_cnt {
			eprintln('FAIL [public-hygiene:no-inline-python-stale] ${k} is clean; remove from scripts/legacy_py_debt.baseline')
			bad++
		}
	}
	return if bad > 0 { 1 } else { 0 }
}

fn list_hygiene_files(repo_root string, explicit_files []string) []string {
	if explicit_files.len > 0 {
		mut out := []string{cap: explicit_files.len}
		prefix := repo_root.trim_right('/') + '/'
		for f in explicit_files {
			if f.starts_with(prefix) {
				out << f[prefix.len..]
			} else {
				out << f
			}
		}
		return out
	}
	git_path := os.find_abs_path_of_executable('git') or { '' }
	if git_path.len > 0 && os.is_dir('${repo_root}/.git') {
		mut p := os.new_process(git_path)
		p.set_args(['-C', repo_root, 'ls-files', '-co', '--exclude-standard'])
		p.set_redirect_stdio()
		p.run()
		out_str := p.stdout_slurp()
		p.wait()
		code := p.code
		p.close()
		if code == 0 {
			mut out := []string{cap: 1600}
			for line in out_str.split_into_lines() {
				if line.len > 0 {
					out << line
				}
			}
			return out
		}
	}
	abs_files := walk_corpus(repo_root, default_skip_dirs())
	prefix := repo_root.trim_right('/') + '/'
	mut rels := []string{cap: abs_files.len}
	for f in abs_files {
		if f.starts_with(prefix) {
			rels << f[prefix.len..]
		}
	}
	return rels
}

fn run_public_hygiene(repo_root string, explicit_files []string) int {
	clean_root := repo_root.trim_right('/')
	files := list_hygiene_files(clean_root, explicit_files)
	if files.len == 0 {
		eprintln('FATAL: no files found to scan under ${clean_root}')
		return 2
	}

	mut filename_hits := 0
	mut scan_targets := []string{cap: files.len}
	for f in files {
		full := '${clean_root}/${f}'
		if !os.is_file(full) {
			continue
		}
		if has_internal_host_in_name(f) {
			eprintln('FAIL [public-hygiene:internal-host-filename] forbidden internal host in filename: ${f}')
			filename_hits++
			continue
		}
		if is_forbidden_dynamic_script(f) {
			eprintln('FAIL [public-hygiene:dynamic-script] forbidden script file: ${f}')
			filename_hits++
			continue
		}
		if f.ends_with('.js') && f != 'web/admin.js' {
			eprintln('FAIL [public-hygiene:js-outside-web] forbidden JS asset outside web/admin.js: ${f}')
			filename_hits++
			continue
		}
		if f == 'scripts/check_public_hygiene.sh' {
			continue
		}
		scan_targets << f
	}

	ac := new_aho_corasick(build_hygiene_patterns(), false)
	ac_ref := &ac

	worker_outs := parallel_map[HygieneWorkerOut](scan_targets, fn [clean_root, ac_ref] (chunk []string) HygieneWorkerOut {
		mut out := HygieneWorkerOut{}
		for rel in chunk {
			full := '${clean_root}/${rel}'
			mut mf := open_mapped_file(full) or { continue }
			data := mf.bytes()
			if data.len > 0 && !is_binary_buffer(data) {
				skip_ip := rel == 'src/multimodal/vision_test.v'
				matches := ac_ref.find_all(data)
				if matches.len > 0 {
					mut seen_main_line := map[int]bool{}
					mut seen_ip_line := map[int]bool{}
					for m in matches {
						ok, is_ip := validate_hygiene_match(data, m, skip_ip)
						if !ok {
							continue
						}
						lno, text := line_info_at(data, m.start)
						if is_ip {
							if lno !in seen_ip_line {
								seen_ip_line[lno] = true
								out.content_hits << HygieneHit{
									is_ip: true
									file:  rel
									line:  lno
									text:  text
								}
							}
						} else {
							if lno !in seen_main_line {
								seen_main_line[lno] = true
								out.content_hits << HygieneHit{
									is_ip: false
									file:  rel
									line:  lno
									text:  text
								}
							}
						}
					}
				}
				if rel.starts_with('scripts/') && rel.ends_with('.sh') {
					scan_inline_sh_buffer(rel, data, mut out.inline_hits)
				}
			}
			mf.close()
		}
		return out
	})

	mut total_hits := filename_hits
	mut all_inline := []InlineHit{}
	for wo in worker_outs {
		for h in wo.content_hits {
			if h.is_ip {
				eprintln('FAIL [public-hygiene:ip] ${h.file}:${h.line}:${h.text}')
			} else {
				eprintln('FAIL [public-hygiene] ${h.file}:${h.line}:${h.text}')
			}
			total_hits++
		}
		for ih in wo.inline_hits {
			all_inline << ih
		}
	}

	baseline_path := '${clean_root}/scripts/legacy_py_debt.baseline'
	if eval_inline_baseline(baseline_path, all_inline) != 0 {
		total_hits++
	}

	if total_hits > 0 {
		eprintln('VERDICT: RED (public-repo hygiene violations found)')
		return 1
	}
	println('[PASS] public-hygiene (0 violations across ${files.len} tracked+untracked files)')
	return 0
}
