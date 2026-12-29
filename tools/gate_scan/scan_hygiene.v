module main

import corpus
import crypto.sha256
import os

struct HashedDenyEntry {
	pat_idx    int
	length     int
	fnv64      u64
	sha256_p16 string
}

struct HashedHygieneMatcher {
	entries   []HashedDenyEntry
	max_len   int
	has_len   [32]bool
	slots_fnv [128]u64
	slots_idx [128]int
}

const hygiene_fnv64_offset = u64(14695981039346656037)
const hygiene_fnv64_prime = u64(1099511628211)
const hygiene_host_len = 5
const hygiene_host_fnv64 = u64(0x7bcdabab024fb660)
const hygiene_host_sha256_p16 = '120ba2b45d1cde2a'

@[inline]
fn hygiene_lower_byte(c u8) u8 {
	return if c >= `A` && c <= `Z` { c + 32 } else { c }
}

fn sha256_prefix16_lower(data []u8, start int, length int) string {
	mut lowered := []u8{cap: length}
	end := start + length
	for i := start; i < end; i++ {
		lowered << hygiene_lower_byte(data[i])
	}
	return sha256.sum(lowered).hex()[..16]
}

// hashed_hygiene_entries stores only SHA-256 prefix-16 digests, lengths, and
// FNV-1a-64 prefilters so scanner source embeds zero blocked tokens verbatim.
fn hashed_hygiene_entries() []HashedDenyEntry {
	return [
		HashedDenyEntry{ pat_idx: 0, length: 6, fnv64: u64(0xa7d4cf956e556eda), sha256_p16: '3b122b9d4638c4dd' },
		HashedDenyEntry{ pat_idx: 1, length: 7, fnv64: u64(0xf9eaf160672ae7ab), sha256_p16: '3e44fb009899c0f9' },
		HashedDenyEntry{ pat_idx: 2, length: 12, fnv64: u64(0x0cb66cb1837fb505), sha256_p16: 'bb8f7531e6ba044b' },
		HashedDenyEntry{ pat_idx: 3, length: 21, fnv64: u64(0x9838d423d3d52cbc), sha256_p16: '491682866bca9b05' },
		HashedDenyEntry{ pat_idx: 4, length: 12, fnv64: u64(0xc137592ba1db5a8e), sha256_p16: '8966184e898a41e4' },
		HashedDenyEntry{ pat_idx: 5, length: 12, fnv64: u64(0xdefe8a3f2efe0db1), sha256_p16: '418bef2c1ea34a49' },
		HashedDenyEntry{ pat_idx: 6, length: 7, fnv64: u64(0x7615c74a42f3d662), sha256_p16: 'fb6f50b2ed61dc9c' },
		HashedDenyEntry{ pat_idx: 7, length: 19, fnv64: u64(0xdf599483c8cc11e7), sha256_p16: 'ff32fb27d8089e8e' },
		HashedDenyEntry{ pat_idx: 8, length: 18, fnv64: u64(0x6ba600bcb227875e), sha256_p16: 'add4a095f2c358b7' },
		HashedDenyEntry{ pat_idx: 9, length: hygiene_host_len, fnv64: hygiene_host_fnv64, sha256_p16: hygiene_host_sha256_p16 },
		HashedDenyEntry{ pat_idx: 10, length: 12, fnv64: u64(0x0da3d23e6990a3b1), sha256_p16: '97f1fbd3a07dbd33' },
		HashedDenyEntry{ pat_idx: 11, length: 11, fnv64: u64(0x4c25b48ba08ad636), sha256_p16: '5be428a475e10a7f' },
		HashedDenyEntry{ pat_idx: 12, length: 15, fnv64: u64(0x71edf5c5876d2af9), sha256_p16: '6f085728c2377385' },
		HashedDenyEntry{ pat_idx: 13, length: 13, fnv64: u64(0x293b063f92a67d44), sha256_p16: 'd9f595737a359282' },
		HashedDenyEntry{ pat_idx: 14, length: 7, fnv64: u64(0x560102507e3595e1), sha256_p16: '082c23067d409e64' },
		HashedDenyEntry{ pat_idx: 15, length: 10, fnv64: u64(0xf08e806de03762f0), sha256_p16: '29630d82ffa90155' },
		HashedDenyEntry{ pat_idx: 16, length: 10, fnv64: u64(0x0a3f62c8f7cabf86), sha256_p16: '60ff5c2d880d8638' },
		HashedDenyEntry{ pat_idx: 17, length: 12, fnv64: u64(0xd21cb0cc1ad1b771), sha256_p16: '7c3ae11e657631ce' },
		HashedDenyEntry{ pat_idx: 18, length: 12, fnv64: u64(0x1ab88d9e9d572b1a), sha256_p16: 'f8a3479d14490c09' },
		HashedDenyEntry{ pat_idx: 19, length: 11, fnv64: u64(0xad60187c15e56f2b), sha256_p16: '964ac76a27f34817' },
		HashedDenyEntry{ pat_idx: 20, length: 13, fnv64: u64(0x2bfebe438b41c5a0), sha256_p16: 'fe9a8e123275b32a' },
		HashedDenyEntry{ pat_idx: 21, length: 23, fnv64: u64(0x45b5ff63900b1a53), sha256_p16: '92f438ce35b82a5c' },
		HashedDenyEntry{ pat_idx: 22, length: 25, fnv64: u64(0xa03402cc64e1be24), sha256_p16: 'bc86e3e5171daf63' },
		HashedDenyEntry{ pat_idx: 23, length: 4, fnv64: u64(0x0d826ff0f88e5456), sha256_p16: '80a1d3055e44c269' },
		HashedDenyEntry{ pat_idx: 24, length: 8, fnv64: u64(0x84d39010429c06ea), sha256_p16: '89717ddba1be520e' },
	]
}

fn new_hashed_hygiene_matcher() HashedHygieneMatcher {
	entries := hashed_hygiene_entries()
	mut has_len := [32]bool{}
	mut slots_fnv := [128]u64{}
	mut slots_idx := [128]int{}
	for k := 0; k < 128; k++ {
		slots_idx[k] = -1
	}
	mut max_len := 0
	for ei, e in entries {
		if e.length > 0 && e.length < 32 {
			has_len[e.length] = true
			if e.length > max_len {
				max_len = e.length
			}
		}
		mut slot := int(e.fnv64 & u64(127))
		for slots_idx[slot] >= 0 {
			slot = (slot + 1) & 127
		}
		slots_fnv[slot] = e.fnv64
		slots_idx[slot] = ei
	}
	return HashedHygieneMatcher{
		entries:   entries
		max_len:   max_len
		has_len:   has_len
		slots_fnv: slots_fnv
		slots_idx: slots_idx
	}
}

fn (m &HashedHygieneMatcher) find_all(data []u8) []AcMatch {
	n := data.len
	mut hits := []AcMatch{}
	if n == 0 || m.max_len <= 0 {
		return hits
	}
	for i := 0; i < n; i++ {
		mut h := hygiene_fnv64_offset
		mut pos := i
		for l := 1; l <= m.max_len && pos < n; l++ {
			h ^= u64(hygiene_lower_byte(data[pos]))
			h *= hygiene_fnv64_prime
			pos++
			if !m.has_len[l] {
				continue
			}
			mut slot := int(h & u64(127))
			for {
				ei := m.slots_idx[slot]
				if ei < 0 {
					break
				}
				if m.slots_fnv[slot] == h && m.entries[ei].length == l {
					if sha256_prefix16_lower(data, i, l) == m.entries[ei].sha256_p16 {
						hits << AcMatch{
							start:   i
							end:     pos
							pat_idx: m.entries[ei].pat_idx
						}
						break
					}
				}
				slot = (slot + 1) & 127
			}
		}
	}
	return hits
}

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
	if name.len < hygiene_host_len {
		return false
	}
	data := name.bytes()
	limit := data.len - hygiene_host_len
	for i := 0; i <= limit; i++ {
		mut h := hygiene_fnv64_offset
		for j := 0; j < hygiene_host_len; j++ {
			h ^= u64(hygiene_lower_byte(data[i + j]))
			h *= hygiene_fnv64_prime
		}
		if h != hygiene_host_fnv64 {
			continue
		}
		if sha256_prefix16_lower(data, i, hygiene_host_len) != hygiene_host_sha256_p16 {
			continue
		}
		left_ok := i == 0 || !is_alnum(data[i - 1])
		right_i := i + hygiene_host_len
		right_ok := right_i >= data.len || !is_alnum(data[right_i])
		if left_ok && right_ok {
			return true
		}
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

// is_allowed_admin_js permits only the ES-module shim and modular Admin UI
// sources embedded by tools/admin-ui/gen_assets.sh, rejecting traversal paths.
fn is_allowed_admin_js(rel string) bool {
	if !rel.ends_with('.js') {
		return false
	}
	if rel == 'web/admin.js' {
		return true
	}
	return rel.starts_with('web/admin/js/') && !rel.contains('..') && !rel.contains('\\')
		&& !rel.contains('//')
}

fn parse_uint_digits(data []u8, pos int) (int, int) {
	mut i := pos
	mut val := 0
	for i < data.len && corpus.is_digit(data[i]) {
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
			right_ok := e >= n || !corpus.is_ident_char(data[e])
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
			if s > 0 && corpus.is_ident_char(data[s - 1]) {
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
			if p < n && corpus.is_ident_char(data[p]) {
				return false, true
			}
			return true, true
		}
		24 {
			// RFC1918 LAN range
			if skip_ip {
				return false, true
			}
			if s > 0 && corpus.is_ident_char(data[s - 1]) {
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
			if p < n && corpus.is_ident_char(data[p]) {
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

fn eval_inline_hard_zero(hits []InlineHit) int {
	for h in hits {
		eprintln('FAIL [public-hygiene:no-inline-python] ${h.file}:${h.line}: ${h.text}')
	}
	return if hits.len > 0 { 1 } else { 0 }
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
	abs_files := corpus.walk_corpus(repo_root, corpus.default_skip_dirs())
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
		if f.ends_with('.js') && !is_allowed_admin_js(f) {
			eprintln('FAIL [public-hygiene:js-outside-web] forbidden JS asset outside web/admin.js or web/admin/js/: ${f}')
			filename_hits++
			continue
		}
		if f == 'scripts/check_public_hygiene.sh' {
			continue
		}
		scan_targets << f
	}

	ac := new_hashed_hygiene_matcher()
	ac_ref := &ac

	worker_outs := corpus.parallel_map[HygieneWorkerOut](scan_targets, fn [clean_root, ac_ref] (chunk []string) HygieneWorkerOut {
		mut out := HygieneWorkerOut{}
		for rel in chunk {
			full := '${clean_root}/${rel}'
			mut mf := corpus.open_mapped_file(full) or { continue }
			data := mf.bytes()
			if data.len > 0 && !corpus.is_binary_buffer(data) {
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

	if eval_inline_hard_zero(all_inline) != 0 {
		total_hits++
	}

	if total_hits > 0 {
		eprintln('VERDICT: RED (public-repo hygiene violations found)')
		return 1
	}
	println('[PASS] public-hygiene (0 violations across ${files.len} tracked+untracked files)')
	return 0
}
