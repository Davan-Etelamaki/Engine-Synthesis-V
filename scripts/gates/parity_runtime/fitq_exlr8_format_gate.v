// fitq_exlr8_format_gate.v — Compiled static scanner for scripts/gates/parity_runtime/fitq_exlr8_format_gate.sh.
// Enforces fail-closed FITQ container-version dispatch, fail-closed unknown/deferred
// architecture resolution, and explicit fail-closed EXLR8 slice/vision errors.
module main

import os
import strings

fn is_space(c u8) bool {
	return c == 32 || c == 9 || c == 10 || c == 13 || c == 11 || c == 12
}

fn is_ident_start(c u8) bool {
	return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c == 95
}

fn is_ident_char(c u8) bool {
	return is_ident_start(c) || (c >= 48 && c <= 57)
}

fn has_substr(hay string, needle string) bool {
	if needle.len == 0 {
		return true
	}
	return hay.contains(needle)
}

fn starts_with_str(s string, prefix string) bool {
	return s.len >= prefix.len && s[0..prefix.len] == prefix
}

fn ends_with_str(s string, suffix string) bool {
	return s.len >= suffix.len && s[s.len - suffix.len..s.len] == suffix
}

fn window(text string, start int, count int) string {
	if start < 0 {
		return ''
	}
	if start >= text.len {
		return ''
	}
	mut e := start + count
	if e > text.len {
		e = text.len
	}
	if e <= start {
		return ''
	}
	return text[start..e]
}

fn read_text(path string) string {
	return os.read_file(path) or {
		eprintln('[fitq_exlr8_format_gate] ERROR: cannot read file: ${path}')
		panic('fitq_exlr8_format_scan read failed')
	}
}

struct ScannedFile {
	rel      string
	stripped string
}

fn is_raw_quote_at(s string, pos int) bool {
	if pos <= 0 || pos >= s.len {
		return false
	}
	ch := s[pos]
	if ch != 39 && ch != 34 {
		return false
	}
	if s[pos - 1] != 114 {
		return false
	}
	return pos == 1 || !is_ident_char(s[pos - 2])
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
	mut out := []ScannedFile{cap: files.len}
	for path in files {
		out << ScannedFile{
			rel:      rel_path(path, root)
			stripped: strip_comments(read_text(path))
		}
	}
	return out
}

fn rel_path(path string, root string) string {
	prefix := root + '/'
	if starts_with_str(path, prefix) {
		return path[prefix.len..path.len]
	}
	return path
}

// strip_comments removes // and nested /* /* */ */ comments while preserving V strings (including raw r'...' / r"..." and multi-line strings) and newlines.
fn strip_comments(text string) string {
	mut b := strings.new_builder(text.len)
	mut i := 0
	mut block_depth := 0
	mut in_str := false
	mut q := u8(0)
	mut esc := false
	mut raw_str := false
	for i < text.len {
		ch := text[i]
		if block_depth > 0 {
			if ch == 47 && i + 1 < text.len && text[i + 1] == 42 {
				block_depth++
				b.write_u8(32)
				b.write_u8(32)
				i += 2
				continue
			}
			if ch == 42 && i + 1 < text.len && text[i + 1] == 47 {
				block_depth--
				b.write_u8(32)
				b.write_u8(32)
				i += 2
				continue
			}
			if ch == 10 {
				b.write_u8(10)
			} else {
				b.write_u8(32)
			}
			i++
			continue
		}
		if in_str {
			b.write_u8(ch)
			if !raw_str {
				if esc {
					esc = false
					i++
					continue
				}
				if ch == 92 {
					esc = true
					i++
					continue
				}
			}
			if ch == q {
				in_str = false
				raw_str = false
			}
			i++
			continue
		}
		if ch == 47 && i + 1 < text.len && text[i + 1] == 47 {
			for i < text.len && text[i] != 10 {
				b.write_u8(32)
				i++
			}
			continue
		}
		if ch == 47 && i + 1 < text.len && text[i + 1] == 42 {
			block_depth = 1
			b.write_u8(32)
			b.write_u8(32)
			i += 2
			continue
		}
		if ch == 34 || ch == 39 || ch == 96 {
			in_str = true
			q = ch
			raw_str = is_raw_quote_at(text, i)
			esc = false
		}
		b.write_u8(ch)
		i++
	}
	return b.str()
}

fn squeeze_ws(text string) string {
	mut b := strings.new_builder(text.len)
	for i := 0; i < text.len; i++ {
		ch := text[i]
		if !is_space(ch) {
			b.write_u8(ch)
		}
	}
	return b.str()
}

// find_matching_delim returns the index of the matching close delimiter, or -1.
fn find_matching_delim(text string, open_idx int, open_ch u8, close_ch u8) int {
	mut depth := 0
	mut i := open_idx
	mut in_str := false
	mut q := u8(0)
	mut esc := false
	mut raw_str := false
	for i < text.len {
		ch := text[i]
		if in_str {
			if !raw_str {
				if esc {
					esc = false
					i++
					continue
				}
				if ch == 92 {
					esc = true
					i++
					continue
				}
			}
			if ch == q {
				in_str = false
				raw_str = false
			}
			i++
			continue
		}
		if ch == 34 || ch == 39 || ch == 96 {
			in_str = true
			q = ch
			raw_str = is_raw_quote_at(text, i)
			esc = false
			i++
			continue
		}
		if ch == open_ch {
			depth++
		} else if ch == close_ch {
			depth--
			if depth == 0 {
				return i
			}
		}
		i++
	}
	return -1
}

// find_fn_body_text locates a free function definition by name and returns its
// brace-delimited body with comments already stripped (empty when absent).
fn find_fn_body_text(text string, name string) string {
	mut i := 0
	for i + 2 < text.len {
		if text[i] == 102 && text[i + 1] == 110 && i + 2 < text.len && is_space(text[i + 2]) {
			mut j := i + 2
			for j < text.len && is_space(text[j]) {
				j++
			}
			mut s := j
			for j < text.len && is_ident_char(text[j]) {
				j++
			}
			if j > s && text[s..j] == name {
				mut k := j
				for k < text.len && text[k] != 123 {
					k++
				}
				if k < text.len {
					end := find_matching_delim(text, k, 123, 125)
					if end > k {
						return text[k..end + 1]
					}
				}
				return ''
			}
			i = j
			continue
		}
		i++
	}
	return ''
}

fn is_decl_context(text string, pos int) bool {
	mut s := pos - 100
	if s < 0 {
		s = 0
	}
	mut k := pos - 1
	for k >= s {
		if text[k] == 10 {
			s = k + 1
			break
		}
		k--
	}
	prev := window(text, s, pos - s)
	return has_substr(prev, 'fn ') || has_substr(prev, 'fn\t') || has_substr(prev, 'fn(')
}

// find_call_positions returns positions of non-declaration identifier("(" calls.
fn find_call_positions(text string, name string) []int {
	mut out := []int{}
	needle := name + '('
	if text.len < needle.len {
		return out
	}
	mut i := text.index_after_(needle, 0)
	for i >= 0 {
		if (i == 0 || !is_ident_char(text[i - 1])) && !is_decl_context(text, i) {
			out << i
		}
		i = text.index_after_(needle, i + 1)
	}
	return out
}

fn call_end_after(text string, pos int, name string) int {
	mut k := pos + name.len
	for k < text.len && is_space(text[k]) {
		k++
	}
	if k >= text.len || text[k] != 40 {
		return -1
	}
	end := find_matching_delim(text, k, 40, 41)
	if end < 0 {
		return -1
	}
	return end + 1
}

fn check_fitq_versions(files []ScannedFile, mut hits []string) {
	mut defs := 0
	for sf in files {
		t := sf.stripped
		if !has_substr(t, 'fitq_supported_container_versions') {
			continue
		}
		body := find_fn_body_text(t, 'fitq_supported_container_versions')
		if body == '' {
			continue
		}
		defs++
		norm := squeeze_ws(body)
		if norm != '{return[u32(1)]}' {
			hits << '${sf.rel}: fitq_supported_container_versions() must be exactly [u32(1)], got normalized body ${norm}'
		}
	}
	if defs == 0 {
		hits << 'fitq_supported_container_versions() definition not found in non-test src/**/*.v'
	}
}

fn check_fitq_v2_rejected(files []ScannedFile, mut hits []string) {
	mut pv_defs := 0
	mut prefix_defs := 0
	for sf in files {
		rel := sf.rel
		t := sf.stripped
		if has_substr(t, 'fitq_parse_container_version') {
			body := find_fn_body_text(t, 'fitq_parse_container_version')
			if body != '' {
				pv_defs++
				norm := squeeze_ws(body)
				if !has_substr(norm, 'matchversion{1{FitqContainerVersion.v1}') {
					hits << '${rel}: fitq_parse_container_version must explicitly dispatch version 1 to FitqContainerVersion.v1'
				}
				if !has_substr(norm, 'else{returnerror(') {
					hits << '${rel}: fitq_parse_container_version else branch must return error (fail-closed for v2/unknown)'
				}
				if has_substr(norm, 'FitqContainerVersion.v2') || has_substr(norm, '2{') {
					hits << '${rel}: fitq_parse_container_version accepts container version 2; only v1 is supported'
				}
			}
		}
		if has_substr(t, 'fitq_parse_prefix') {
			body := find_fn_body_text(t, 'fitq_parse_prefix')
			if body != '' {
				prefix_defs++
				norm := squeeze_ws(body)
				propagates := has_substr(norm, 'fitq_parse_container_version(version)!')
					|| has_substr(norm, 'fitq_parse_container_version(version)or{returnerror(')
					|| (has_substr(norm, 'version!=1') && has_substr(norm, 'returnerror('))
				if !propagates {
					hits << '${rel}: fitq_parse_prefix must reject v2/unknown via fitq_parse_container_version or explicit version != 1 return error'
				}
				if has_substr(norm, 'fitq_parse_container_version(version)or{fitq_parse_container_version') {
					hits << '${rel}: fitq_parse_prefix swallows parse_container_version error'
				}
			}
		}
		// Every call site must propagate/return error (never ignore rc).
		positions := find_call_positions(t, 'fitq_parse_container_version')
		for pos in positions {
			end := call_end_after(t, pos, 'fitq_parse_container_version')
			if end < 0 {
				continue
			}
			tail := squeeze_ws(window(t, end, 600))
			if starts_with_str(tail, '!') {
				continue
			}
			if starts_with_str(tail, 'or{') && has_substr(tail, 'returnerror(') {
				continue
			}
			hits << '${rel}: fitq_parse_container_version call does not fail closed (expected ! or or { return error(...) })'
		}
	}
	if pv_defs == 0 {
		hits << 'fitq_parse_container_version definition not found in non-test src/**/*.v'
	}
	if prefix_defs == 0 {
		hits << 'fitq_parse_prefix definition not found in non-test src/**/*.v'
	}
}

fn check_architecture_resolution(files []ScannedFile, mut hits []string) {
	mut hf_calls := 0
	mut gguf_calls := 0
	for sf in files {
		rel := sf.rel
		t := sf.stripped
		has_resolve := has_substr(t, 'resolve_by_hf_arch') || has_substr(t, 'resolve_by_gguf_arch')
		if !has_resolve {
			continue
		}
		norm := squeeze_ws(t)
		if has_substr(norm, 'fams[0]') {
			hits << '${rel}: fail-open architecture fallback fams[0] detected; unknown/deferred architecture must return error'
		}
		if has_substr(norm, 'ArchFamilyDescriptor{}') {
			hits << '${rel}: fail-open default ArchFamilyDescriptor{} construction detected; unknown/deferred architecture must return error'
		}
		symbols := ['resolve_by_hf_arch', 'resolve_by_gguf_arch']
		for sym in symbols {
			positions := find_call_positions(t, sym)
			if positions.len > 0 {
				if sym == 'resolve_by_hf_arch' {
					hf_calls += positions.len
				} else {
					gguf_calls += positions.len
				}
			}
			for pos in positions {
				end := call_end_after(t, pos, sym)
				if end < 0 {
					continue
				}
				tail := squeeze_ws(window(t, end, 800))
				if starts_with_str(tail, '!') {
					continue
				}
				if starts_with_str(tail, 'or{') && has_substr(tail, 'returnerror(') {
					continue
				}
				hits << '${rel}: ${sym} resolution must fail closed on unknown/deferred architecture (! or or { return error(...) })'
			}
		}
	}
	if hf_calls == 0 {
		hits << 'resolve_by_hf_arch call not found in non-test src/**/*.v'
	}
	if gguf_calls == 0 {
		hits << 'resolve_by_gguf_arch call not found in non-test src/**/*.v'
	}
}

fn check_exlr8_slice_vision(files []ScannedFile, mut hits []string) {
	mut vision_error := false
	mut slice_error_msg := false
	mut meta_defs := 0
	mut tensor_defs := 0
	for sf in files {
		rel := sf.rel
		t := sf.stripped
		// Scan every explicit return error(...) message window.
		mut i := t.index_after_('return error(', 0)
		for i >= 0 {
			msg := window(t, i, 500).to_lower()
			if has_substr(msg, 'exlr8') && has_substr(msg, 'vision') {
				vision_error = true
			}
			if has_substr(msg, 'exlr8') && has_substr(msg, 'slice') {
				slice_error_msg = true
			}
			i = t.index_after_('return error(', i + 13)
		}
		if has_substr(t, 'exlr8_manifest_slices_meta_validate') {
			body := find_fn_body_text(t, 'exlr8_manifest_slices_meta_validate')
			if body != '' {
				meta_defs++
				norm := squeeze_ws(body)
				if !has_substr(norm, 'returnerror(') {
					hits << '${rel}: exlr8_manifest_slices_meta_validate must contain explicit return error(...) fail-closed paths'
				}
				if has_substr(norm, 'slices') && !has_substr(norm, 'returnerror(') {
					hits << '${rel}: exlr8_manifest_slices_meta_validate accepts slices metadata without a fail-closed error'
				}
			}
		}
		if has_substr(t, 'exlr8_manifest_validate_slice_tensor') {
			body := find_fn_body_text(t, 'exlr8_manifest_validate_slice_tensor')
			if body != '' {
				tensor_defs++
				norm := squeeze_ws(body)
				if !has_substr(norm, 'returnerror(') {
					hits << '${rel}: exlr8_manifest_validate_slice_tensor must contain explicit return error(...) fail-closed paths'
				}
			}
		}
	}
	if !vision_error {
		hits << 'EXLR8 vision behavior has no explicit fail-closed return error(...) naming both EXLR8 and vision'
	}
	if meta_defs == 0 {
		hits << 'exlr8_manifest_slices_meta_validate definition not found in non-test src/**/*.v'
	}
	if tensor_defs == 0 {
		hits << 'exlr8_manifest_validate_slice_tensor definition not found in non-test src/**/*.v'
	}
	if !slice_error_msg {
		hits << 'EXLR8 slice behavior has no explicit fail-closed return error(...) naming both EXLR8 and slice'
	}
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
		eprintln('[fitq_exlr8_format_gate] ERROR: root does not exist: ${root}')
		exit(2)
	}
	files := collect_prod_files(root)
	mut c1 := []string{}
	mut c2 := []string{}
	mut c3 := []string{}
	mut c4 := []string{}
	if files.len > 0 {
		scanned := load_scanned_files(files, root)
		check_fitq_versions(scanned, mut c1)
		check_fitq_v2_rejected(scanned, mut c2)
		check_architecture_resolution(scanned, mut c3)
		check_exlr8_slice_vision(scanned, mut c4)
	}
	println('=== fitq_exlr8_format_gate.sh ===')
	println('root: ${root} (files=${files.len})')
	println('check1_fitq_supported_versions_exact_1: ${c1.len}')
	println('check2_fitq_v2_rejected: ${c2.len}')
	println('check3_architecture_resolution_fail_closed: ${c3.len}')
	println('check4_exlr8_slice_vision_fail_closed: ${c4.len}')
	mut failed := false
	if c1.len > 0 {
		eprintln('[FAIL] CHECK 1 (fitq_supported_container_versions() must be exactly [1]):')
		for h in c1 {
			eprintln(h)
		}
		failed = true
	}
	if c2.len > 0 {
		eprintln('[FAIL] CHECK 2 (FITQ v2 must be rejected by parse_container_version/prefix):')
		for h in c2 {
			eprintln(h)
		}
		failed = true
	}
	if c3.len > 0 {
		eprintln('[FAIL] CHECK 3 (unknown/deferred architecture resolution must be fail-closed):')
		for h in c3 {
			eprintln(h)
		}
		failed = true
	}
	if c4.len > 0 {
		eprintln('[FAIL] CHECK 4 (EXLR8 slice/vision behavior must have explicit fail-closed errors):')
		for h in c4 {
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
