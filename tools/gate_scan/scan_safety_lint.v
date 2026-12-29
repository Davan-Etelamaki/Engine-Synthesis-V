// Scope: Static safety scanner for es_gate_scan covering stale/unused ignore
// directives, omission placeholder ellipses, mutex held across blocking I/O,
// and CUDA static hazards (__ldg on mutable scratch, unguarded cudaFree,
// non-const __device__ mutable scratch arrays).
module main

import corpus
import os

struct SafetyFinding {
	code   string
	rel    string
	line   int
	detail string
}

fn blocking_io_patterns() []string {
	return [
		'os.read_file(',
		'os.read_bytes(',
		'os.write_file(',
		'os.exec(',
		'os.execute(',
		'http.fetch(',
		'http.get(',
		'http.post(',
		'C.read(',
		'C.write(',
		'C.recv(',
		'C.send(',
	]
}

fn new_blocking_io_ac() AhoCorasick {
	return new_aho_corasick(blocking_io_patterns(), false)
}

fn is_blocking_io_call(line string, ac &AhoCorasick) string {
	matches := ac.find_all(line.bytes())
	if matches.len == 0 {
		return ''
	}
	pats := blocking_io_patterns()
	return pats[matches[0].pat_idx].trim_right('(')
}

fn line_has_omission_placeholder(trimmed string) string {
	lower := trimmed.to_lower()
	if trimmed.starts_with('//') || trimmed.starts_with('/*') || trimmed.starts_with('*') {
		for marker in [
			'rest unchanged',
			'existing code',
			'remaining code',
			'omitted for brevity',
			'unchanged code',
			'left as an exercise',
			'insert code here',
		] {
			if lower.contains(marker) {
				return marker
			}
		}
		body := trimmed.trim_left('/* \t').trim_right('*/ \t')
		if body == '...' || body.starts_with('... ') || body.ends_with(' ...') {
			return '...'
		}
	}
	return ''
}

fn is_stale_ignore_comment(trimmed string) (bool, string) {
	lower := trimmed.to_lower()
	for pfx in ['// nolint', '//nolint', '// es-ignore', '//es-ignore', '// gate-ignore',
		'//gate-ignore'] {
		if lower.starts_with(pfx) {
			if lower.contains(':') {
				rule := lower.all_after(':').trim_space()
				if rule.len == 0 {
					return true, 'empty ignore rule list'
				}
				return false, rule
			}
			return true, 'bare ignore directive with no rule id'
		}
	}
	return false, ''
}

fn is_banned_c_func_name(name string) bool {
	return name in ['sprintf', 'vsprintf', 'strcpy', 'strcat', 'gets', 'stpcpy', 'wcscpy',
		'wcscat', 'mktemp', 'tmpnam', 'getwd']
}

// scan_banned_c_funcs detects unconditionally unsafe C library calls using
// comment/string/char-aware lexing (bare calls in .c/.h/.cu/.cuh; C.<fn>( in .v).
fn scan_banned_c_funcs(rel string, content string) []SafetyFinding {
	is_v := rel.ends_with('.v')
	is_c := rel.ends_with('.c') || rel.ends_with('.h') || rel.ends_with('.cu')
		|| rel.ends_with('.cuh')
	if !is_v && !is_c {
		return []SafetyFinding{}
	}
	raw := content.bytes()
	code := strip_to_code_bytes(raw, if is_v { Lang.lang_v } else { Lang.lang_c })
	mut out := []SafetyFinding{}
	mut line_no := 1
	mut i := 0
	n := code.len
	for i < n {
		c := code[i]
		if c == `\n` {
			line_no++
			i++
			continue
		}
		if !is_ident_start(c) {
			i++
			continue
		}
		start := i
		i++
		for i < n && corpus.is_ident_char(code[i]) {
			i++
		}
		tok := code[start..i].bytestr()
		if !is_banned_c_func_name(tok) {
			continue
		}
		if is_v {
			// Require explicit `C.<banned>(` so V stdlib `os.getwd()` never false-positives.
			if start < 2 || code[start - 1] != `.` || code[start - 2] != `C` {
				continue
			}
			if start >= 3 && corpus.is_ident_char(code[start - 3]) {
				continue
			}
		} else {
			// Skip struct/namespace member calls: obj.strcpy(, obj->strcpy(, ns::strcpy(.
			mut p := start - 1
			for p >= 0 && is_space(code[p]) {
				p--
			}
			if p >= 0 && code[p] == `.` {
				continue
			}
			if p >= 1 && ((code[p - 1] == `-` && code[p] == `>`)
				|| (code[p - 1] == `:` && code[p] == `:`)) {
				continue
			}
		}
		mut q := i
		for q < n && is_space(code[q]) {
			q++
		}
		if q < n && code[q] == `(` {
			out << SafetyFinding{
				code:   'BANNEDFUNC'
				rel:    rel
				line:   line_no
				detail: 'unsafe C function ${tok}(); use bounded alternative'
			}
		}
	}
	return out
}

fn normalize_cuda_ptr_expr(raw string) string {
	mut s := raw.trim_space()
	for s.starts_with('(') {
		if s.contains(')') {
			after := s.all_after(')').trim_space()
			if after.len > 0 && (is_ident_start(after[0]) || after[0] == `&` || after[0] == `(`) {
				s = after
				continue
			}
		}
		s = s[1..].trim_space()
	}
	if s.starts_with('reinterpret_cast<') || s.starts_with('static_cast<') {
		if gt := s.index('>') {
			s = s[gt + 1..].trim_space().trim_left('(').trim_space()
		}
	}
	s = s.trim_left('&*').trim_space().trim_right(');').trim_space()
	// Collapse array indices (`pool.slots[i].ptr` -> `pool.slots[].ptr`) so pool rollbacks match.
	mut out := []u8{cap: s.len}
	mut depth := 0
	for b in s.bytes() {
		if b == `[` {
			out << b
			depth++
			continue
		}
		if b == `]` {
			if depth > 0 {
				depth--
			}
			out << b
			continue
		}
		if depth == 0 && (corpus.is_ident_char(b) || b == `.` || b == `-` || b == `>`) {
			out << b
		}
	}
	return out.bytestr()
}

fn resolve_ptr_alias(key string, aliases map[string]string) string {
	mut cur := key
	for _ in 0 .. 8 {
		nxt := aliases[cur] or { break }
		if nxt == cur || nxt.len == 0 {
			break
		}
		cur = nxt
	}
	return cur
}

fn is_cuda_safe_non_async_call(name string) bool {
	return name in ['cudaMalloc', 'cudaMallocManaged', 'cudaMallocHost', 'cudaFree', 'cudaMemset',
		'cudaStreamSynchronize', 'cudaDeviceSynchronize', 'cudaGetLastError', 'cudaGetErrorString',
		'cudaGetSymbolAddress', 'cudaStreamIsCapturing', 'cudaGetDevice', 'sizeof', 'fprintf',
		'printf', 'snprintf', 'reinterpret_cast', 'static_cast', 'const_cast', 'if', 'for',
		'while', 'switch', 'return', 'catch', 'lock_guard']
}

fn extract_cuda_alloc_ptrs_from_line(line string, mut alloc_ptrs map[string]bool) {
	for api in ['cudaMalloc(', 'cudaMallocManaged(', 'cudaMallocHost('] {
		mut pos := 0
		for {
			hit := line.index_after_(api, pos)
			if hit < 0 {
				break
			}
			if hit > 0 && corpus.is_ident_char(line[hit - 1]) {
				pos = hit + api.len
				continue
			}
			args := line[hit + api.len..].all_before(')')
			first_arg := args.all_before(',').trim_space()
			key := normalize_cuda_ptr_expr(first_arg)
			if key.len > 0 && is_ident_start(key[0]) {
				alloc_ptrs[key] = true
			}
			pos = hit + api.len
		}
	}
}

fn track_cuda_ptr_alias(line string, alloc_ptrs map[string]bool, mut aliases map[string]string, mut tainted map[string]bool) {
	// Match single assignment `<lhs> = <rhs>;` excluding comparisons.
	mut eq_pos := -1
	for i := 0; i < line.len; i++ {
		if line[i] == `=` {
			prev := if i > 0 { line[i - 1] } else { u8(0) }
			next := if i + 1 < line.len { line[i + 1] } else { u8(0) }
			if prev in [`=`, `!`, `<`, `>`] || next == `=` {
				continue
			}
			eq_pos = i
			break
		}
	}
	if eq_pos <= 0 {
		return
	}
	lhs_raw := line[..eq_pos].trim_space()
	rhs_raw := line[eq_pos + 1..].all_before(';').trim_space()
	if rhs_raw.len == 0 || rhs_raw.contains('(') {
		return
	}
	rhs_key := normalize_cuda_ptr_expr(rhs_raw)
	if rhs_key.len == 0 {
		return
	}
	rhs_root := resolve_ptr_alias(rhs_key, aliases)
	if !(rhs_root in alloc_ptrs || rhs_key in aliases) {
		return
	}
	lhs_parts := lhs_raw.fields()
	if lhs_parts.len == 0 {
		return
	}
	lhs_key := normalize_cuda_ptr_expr(lhs_parts[lhs_parts.len - 1])
	if lhs_key.len > 0 && is_ident_start(lhs_key[0]) && lhs_key != rhs_root {
		aliases[lhs_key] = rhs_root
		if rhs_root in tainted || rhs_key in tainted {
			tainted[lhs_key] = true
			tainted[rhs_root] = true
		}
	}
}

fn mark_cuda_async_taint(line string, alloc_ptrs map[string]bool, aliases map[string]string, mut tainted map[string]bool) (bool, bool) {
	mut saw_async_any := false
	mut invalidated_sync := false
	// Kernel launch `<<<...>>>` taints all tracked pointers referenced and invalidates prior sync.
	if line.contains('<<<') {
		for k, _ in alloc_ptrs {
			tainted[k] = true
		}
		for k, v in aliases {
			tainted[k] = true
			tainted[v] = true
		}
		return true, true
	}
	for api in ['cudaMemsetAsync(', 'cudaMemcpyAsync('] {
		mut pos := 0
		for {
			hit := line.index_after_(api, pos)
			if hit < 0 {
				break
			}
			if hit > 0 && corpus.is_ident_char(line[hit - 1]) {
				pos = hit + api.len
				continue
			}
			invalidated_sync = true
			args_raw := line[hit + api.len..].all_before(')')
			arg_parts := args_raw.split(',')
			max_ptr_args := if api == 'cudaMemcpyAsync(' { 2 } else { 1 }
			mut marked := false
			for ai := 0; ai < arg_parts.len && ai < max_ptr_args; ai++ {
				pk := normalize_cuda_ptr_expr(arg_parts[ai])
				if pk.len > 0 {
					root := resolve_ptr_alias(pk, aliases)
					tainted[pk] = true
					tainted[root] = true
					marked = true
				}
			}
			if !marked {
				saw_async_any = true
			}
			pos = hit + api.len
		}
	}
	// Mark tracked pointers passed to api.matmul(, cublas*/cudnn*/nccl* calls,
	// or any unknown call (fail closed).
	if line.contains('api.matmul(') {
		invalidated_sync = true
		saw_async_any = true
		for k, _ in alloc_ptrs {
			tainted[k] = true
		}
		for k, v in aliases {
			tainted[k] = true
			tainted[v] = true
		}
	}
	mut i := 0
	for i < line.len {
		if !is_ident_start(line[i]) {
			i++
			continue
		}
		s := i
		i++
		for i < line.len && corpus.is_ident_char(line[i]) {
			i++
		}
		cname := line[s..i]
		mut q := i
		for q < line.len && is_space(line[q]) {
			q++
		}
		if q >= line.len || line[q] != `(` || is_cuda_safe_non_async_call(cname) {
			continue
		}
		if cname.starts_with('cublas') || cname.starts_with('cudnn') || cname.starts_with('nccl') {
			invalidated_sync = true
			saw_async_any = true
			for k, _ in alloc_ptrs {
				tainted[k] = true
			}
			for k, v in aliases {
				tainted[k] = true
				tainted[v] = true
			}
		}
		// Extract balanced call argument substring and taint any tracked pointer/alias inside.
		mut pd := 1
		mut r := q + 1
		for r < line.len && pd > 0 {
			if line[r] == `(` {
				pd++
			} else if line[r] == `)` {
				pd--
			}
			r++
		}
		call_args := line[q + 1..if r > q + 1 { r - 1 } else { r }]
		for k, _ in alloc_ptrs {
			base_id := k.all_after_last('.').all_before('[')
			if base_id.len > 0 && call_args.contains(base_id) {
				tainted[k] = true
				invalidated_sync = true
			}
		}
		for ak, root in aliases {
			if ak.len > 0 && call_args.contains(ak) {
				tainted[ak] = true
				tainted[root] = true
				invalidated_sync = true
			}
		}
	}
	return saw_async_any, invalidated_sync
}

struct CudaTaintState {
	tainted   map[string]bool
	async_any bool
	has_sync  bool
}

struct IfBranchFrame {
mut:
	depth      int
	entry      CudaTaintState
	merged     CudaTaintState
	has_merged bool
	has_else   bool
}

fn clone_cuda_taint_state(tainted map[string]bool, async_any bool, has_sync bool) CudaTaintState {
	return CudaTaintState{
		tainted:   tainted.clone()
		async_any: async_any
		has_sync:  has_sync
	}
}

fn merge_cuda_taint_state(a CudaTaintState, b CudaTaintState) CudaTaintState {
	mut merged := a.tainted.clone()
	for k, v in b.tainted {
		if v {
			merged[k] = true
		}
	}
	return CudaTaintState{
		tainted:   merged
		async_any: a.async_any || b.async_any
		has_sync:  a.has_sync && b.has_sync
	}
}

fn split_cuda_brace_segments(line string) []string {
	mut segs := []string{}
	mut start := 0
	mut pd := 0
	for i := 0; i < line.len; i++ {
		ch := line[i]
		if ch == `(` {
			pd++
		} else if ch == `)` && pd > 0 {
			pd--
		} else if pd == 0 && (ch == `{` || ch == `}`) {
			if i > start {
				part := line[start..i].trim_space()
				if part.len > 0 {
					segs << part
				}
			}
			segs << if ch == `{` { '{' } else { '}' }
			start = i + 1
		}
	}
	if start < line.len {
		tail := line[start..].trim_space()
		if tail.len > 0 {
			segs << tail
		}
	}
	return segs
}

fn is_cuda_if_header_only(seg string) bool {
	if !seg.starts_with('if(') && !seg.starts_with('if (') {
		return false
	}
	lp := seg.index('(') or { return false }
	mut pd := 0
	for i := lp; i < seg.len; i++ {
		if seg[i] == `(` {
			pd++
		} else if seg[i] == `)` {
			pd--
			if pd == 0 {
				return i == seg.len - 1
			}
		}
	}
	return false
}

fn strip_cuda_else_prefix(seg string) (bool, string) {
	if seg == 'else' {
		return true, ''
	}
	if seg.starts_with('else ') {
		return true, seg[5..].trim_space()
	}
	if seg.starts_with('else(') {
		return true, seg[4..].trim_space()
	}
	return false, seg
}

fn scan_cuda_if_cond_parens(seg string, start_pd int) (int, int) {
	mut pd := start_pd
	for i := 0; i < seg.len; i++ {
		if seg[i] == `(` {
			pd++
		} else if seg[i] == `)` {
			pd--
			if pd == 0 {
				return 0, i
			}
		}
	}
	return pd, -1
}

fn is_cuda_error_branch_header(line string) bool {
	if !line.starts_with('if ') && !line.starts_with('if(') {
		return false
	}
	return is_cuda_error_cond_text(line)
}

fn is_cuda_error_cond_text(line string) bool {
	if line.contains('!= cudaSuccess') || line.contains('== cudaError')
		|| line.contains('!= CUBLAS_STATUS_SUCCESS') || line.contains('!= 0')
		|| line.contains('< 0') || line.contains('err !=') || line.contains('st !=')
		|| line.contains('status !=') || line.contains('res !=') || line.contains('e !=')
		|| line.contains('== nullptr') || line.contains('== NULL') {
		return true
	}
	trimmed := line.trim_space()
	return (trimmed.starts_with('if (!') || trimmed.starts_with('if(!'))
		&& !trimmed.contains('||') && !trimmed.contains('&&')
		&& !trimmed.contains('>') && !trimmed.contains('<')
}

fn scan_safety_source_with_ac(rel string, content string, io_ac &AhoCorasick) []SafetyFinding {
	mut out := []SafetyFinding{}
	lines := content.split_into_lines()
	is_cuda := rel.ends_with('.cu') || rel.ends_with('.cuh')
	is_v := rel.ends_with('.v')
	is_test := rel.ends_with('_test.v') || rel.contains('tests/cuda/')

	if !is_test {
		out << scan_banned_c_funcs(rel, content)
	}
	cuda_code_lines := if is_cuda && !is_test {
		strip_to_code_bytes(content.bytes(), .lang_c).bytestr().split_into_lines()
	} else {
		[]string{}
	}

	mut mutex_locked := false
	mut lock_line := 0
	mut cur_fn_name := ''
	mut brace_depth := 0
	mut ns_depth := 0
	mut pending_ns := false
	mut ns_brace_stack := []int{}
	mut fn_has_sync := false
	mut fn_async_any := false
	mut alloc_ptrs := map[string]bool{}
	mut ptr_async_used := map[string]bool{}
	mut ptr_aliases := map[string]string{}
	mut err_branch_depths := []int{}
	mut pending_err_branch := false
	mut if_branch_stack := []IfBranchFrame{}
	mut pending_if_frame := IfBranchFrame{}
	mut pending_if_active := false
	mut in_if_cond := false
	mut if_cond_parens := 0
	mut if_cond_is_err := false
	mut if_cond_is_else_chain := false
	mut last_closed_if := IfBranchFrame{}
	mut has_last_closed_if := false
	mut dtor_depth := -1
	mut lambda_cleanup_depth := -1
	mut pending_dtor := false
	mut pending_cleanup_lambda := false

	for idx, raw in lines {
		line_no := idx + 1
		trimmed := raw.trim_space()
		if trimmed.len == 0 {
			continue
		}

		// 1. Omission placeholder detection (comments only — zero false hits on V varargs/slice).
		if !is_test {
			ph := line_has_omission_placeholder(trimmed)
			if ph.len > 0 {
				out << SafetyFinding{
					code:   'OMISSION_PLACEHOLDER'
					rel:    rel
					line:   line_no
					detail: 'placeholder omission marker "${ph}" found'
				}
			}
		}

		// 2. Unused/stale ignore directives.
		stale, rule_info := is_stale_ignore_comment(trimmed)
		if stale {
			out << SafetyFinding{
				code:   'UNUSED_IGNORE'
				rel:    rel
				line:   line_no
				detail: rule_info
			}
		} else if rule_info.len > 0 {
			// Check whether the next non-empty line is code (not EOF or another comment/closing brace).
			mut next_code := ''
			for j := idx + 1; j < lines.len; j++ {
				nt := lines[j].trim_space()
				if nt.len == 0 {
					continue
				}
				next_code = nt
				break
			}
			if next_code.len == 0 || next_code.starts_with('//') || next_code == '}' {
				out << SafetyFinding{
					code:   'UNUSED_IGNORE'
					rel:    rel
					line:   line_no
					detail: 'ignore directive "${rule_info}" has no target code line'
				}
			}
		}

		if trimmed.starts_with('//') || trimmed.starts_with('/*') || trimmed.starts_with('*') {
			continue
		}

		cuda_trimmed := if is_cuda && !is_test && idx < cuda_code_lines.len {
			cuda_code_lines[idx].trim_space()
		} else {
			''
		}

		// Track namespace, `extern "C" {`, and scope-level `struct`/`class` wrappers so
		// functions and methods inside them are recognized at effective depth `ns_depth`
		// and never leak `fn_has_sync` / taint across sibling methods.
		if is_cuda && !is_test && cuda_trimmed.len > 0 && brace_depth == ns_depth {
			is_type_wrapper := (cuda_trimmed.starts_with('struct ')
				|| cuda_trimmed.starts_with('class ')
				|| cuda_trimmed.starts_with('typedef struct ')
				|| (cuda_trimmed.starts_with('template')
				&& (cuda_trimmed.contains('struct ') || cuda_trimmed.contains('class '))))
				&& !cuda_trimmed.contains('(')
			is_scope_wrapper := (cuda_trimmed == 'namespace'
				|| cuda_trimmed.starts_with('namespace ')
				|| (cuda_trimmed.starts_with('extern ') && trimmed.contains('"C"'))
				|| is_type_wrapper) && !cuda_trimmed.ends_with(';')
			if is_scope_wrapper {
				if cuda_trimmed.contains('{') {
					ns_brace_stack << brace_depth + 1
					ns_depth = ns_brace_stack.len
				} else {
					pending_ns = true
				}
			}
		}

		// Track function header and unambiguous C++ destructor / cleanup-lambda scopes.
		if brace_depth == ns_depth {
			if is_v && (trimmed.starts_with('fn ') || trimmed.starts_with('pub fn ')) {
				cur_fn_name = trimmed
				mutex_locked = false
				lock_line = 0
			} else if is_cuda && trimmed.contains('(') && !trimmed.starts_with('#')
				&& !trimmed.ends_with(';') && !trimmed.starts_with('if ')
				&& !trimmed.starts_with('for ') && !trimmed.starts_with('while ')
				&& !trimmed.starts_with('switch ') && !trimmed.starts_with('namespace ')
				&& !trimmed.starts_with('extern ') {
				cur_fn_name = trimmed.to_lower()
				fn_has_sync = false
				fn_async_any = false
				alloc_ptrs.clear()
				ptr_async_used.clear()
				ptr_aliases.clear()
				err_branch_depths.clear()
				pending_err_branch = false
				if_branch_stack.clear()
				pending_if_active = false
				in_if_cond = false
				if_cond_parens = 0
				if_cond_is_err = false
				if_cond_is_else_chain = false
				has_last_closed_if = false
			}
		}
		if is_cuda && !is_test {
			lower_t := trimmed.to_lower()
			if trimmed.starts_with('~') && trimmed.contains('(') && !trimmed.ends_with(';') {
				if trimmed.contains('{') {
					dtor_depth = brace_depth + 1
				} else {
					pending_dtor = true
				}
			} else if (lower_t.contains('auto cleanup = [') || lower_t.contains('auto rollback = ['))
				&& !trimmed.ends_with(';') {
				if trimmed.contains('{') {
					lambda_cleanup_depth = brace_depth + 1
				} else {
					pending_cleanup_lambda = true
				}
			}
		}

		// 3. Mutex held across blocking I/O (V source files).
		if is_v && !is_test {
			if trimmed.contains('.lock()') && !trimmed.contains('defer') {
				mutex_locked = true
				lock_line = line_no
			}
			if trimmed.contains('.unlock()') {
				mutex_locked = false
				lock_line = 0
			}
			if mutex_locked {
				io_call := is_blocking_io_call(trimmed, io_ac)
				if io_call.len > 0 {
					out << SafetyFinding{
						code:   'MUTEX_ACROSS_IO'
						rel:    rel
						line:   line_no
						detail: 'blocking I/O call ${io_call} while mutex locked at line ${lock_line}'
					}
				}
			}
		}

		// 4. CUDA static safety checks (string- and comment-stripped via cuda_code_lines).
		if is_cuda && !is_test && cuda_trimmed.len > 0 {
			for seg in split_cuda_brace_segments(cuda_trimmed) {
				if seg == '{' {
					brace_depth++
					if pending_ns {
						ns_brace_stack << brace_depth
						ns_depth = ns_brace_stack.len
						pending_ns = false
					}
					if pending_dtor {
						dtor_depth = brace_depth
						pending_dtor = false
					}
					if pending_cleanup_lambda {
						lambda_cleanup_depth = brace_depth
						pending_cleanup_lambda = false
					}
					if pending_err_branch {
						err_branch_depths << brace_depth
						pending_err_branch = false
					}
					if pending_if_active {
						pending_if_frame.depth = brace_depth
						if_branch_stack << pending_if_frame
						pending_if_active = false
					}
					has_last_closed_if = false
					continue
				}
				if seg == '}' {
					if brace_depth > 0 {
						brace_depth--
					}
					has_last_closed_if = false
					pending_if_active = false
					pending_err_branch = false
					if if_branch_stack.len > 0
						&& brace_depth < if_branch_stack[if_branch_stack.len - 1].depth {
						mut fr := if_branch_stack.pop()
						cur_state := clone_cuda_taint_state(ptr_async_used, fn_async_any,
							fn_has_sync)
						fr.merged = if fr.has_merged {
							merge_cuda_taint_state(fr.merged, cur_state)
						} else {
							cur_state
						}
						fr.has_merged = true
						final_state := if fr.has_else {
							fr.merged
						} else {
							last_closed_if = fr
							has_last_closed_if = true
							merge_cuda_taint_state(fr.entry, fr.merged)
						}
						ptr_async_used = final_state.tainted.clone()
						fn_async_any = final_state.async_any
						fn_has_sync = final_state.has_sync
					}
					if ns_brace_stack.len > 0
						&& brace_depth < ns_brace_stack[ns_brace_stack.len - 1] {
						ns_brace_stack.pop()
						ns_depth = ns_brace_stack.len
					}
					if dtor_depth > 0 && brace_depth < dtor_depth {
						dtor_depth = -1
					}
					if lambda_cleanup_depth > 0 && brace_depth < lambda_cleanup_depth {
						lambda_cleanup_depth = -1
					}
					if err_branch_depths.len > 0
						&& brace_depth < err_branch_depths[err_branch_depths.len - 1] {
						err_branch_depths.pop()
					}
					if brace_depth <= ns_depth {
						mutex_locked = false
						lock_line = 0
						fn_has_sync = false
						fn_async_any = false
						alloc_ptrs.clear()
						ptr_async_used.clear()
						ptr_aliases.clear()
						err_branch_depths.clear()
						pending_err_branch = false
						if_branch_stack.clear()
						pending_if_active = false
						in_if_cond = false
						if_cond_parens = 0
						if_cond_is_err = false
						if_cond_is_else_chain = false
						has_last_closed_if = false
					}
					continue
				}

				is_else_seg, stmt := strip_cuda_else_prefix(seg)
				mut active_else_chain := false
				mut braceless_else_stmt := false
				if !in_if_cond {
					if is_else_seg {
						if has_last_closed_if && last_closed_if.depth == brace_depth + 1 {
							ptr_async_used = last_closed_if.entry.tainted.clone()
							fn_async_any = last_closed_if.entry.async_any
							fn_has_sync = last_closed_if.entry.has_sync
							pending_if_frame = last_closed_if
							is_if_start := stmt.starts_with('if(') || stmt.starts_with('if (')
							pending_if_frame.has_else = stmt.len == 0 || !is_if_start
							pending_if_active = true
							active_else_chain = true
							has_last_closed_if = false
							if stmt.len == 0 {
								continue
							}
							if !is_if_start {
								braceless_else_stmt = true
							}
						} else {
							has_last_closed_if = false
						}
					} else {
						has_last_closed_if = false
						if pending_if_active && pending_if_frame.has_else {
							// Braceless `else` body on a subsequent line.
							active_else_chain = true
							is_if_start := stmt.starts_with('if(') || stmt.starts_with('if (')
							if !is_if_start {
								braceless_else_stmt = true
							} else {
								pending_if_frame.has_else = false
							}
						} else {
							pending_if_active = false
							pending_err_branch = false
						}
					}
				}

				if stmt.len == 0 {
					continue
				}
				if stmt.contains('__ldg(') {
					lower_line := stmt.to_lower()
					for mut_tok in ['out[', 'dst[', 'scratch[', 'tmp[', 'buf_out[', 'mut_'] {
						if lower_line.contains('__ldg(' + mut_tok)
							|| lower_line.contains('__ldg(&' + mut_tok) {
							out << SafetyFinding{
								code:   'CUDA_UNSAFE_LDG'
								rel:    rel
								line:   line_no
								detail: '__ldg applied to potentially mutable buffer ${mut_tok}'
							}
							break
						}
					}
				}
				if stmt.contains('cudaStreamSynchronize(')
					|| stmt.contains('cudaDeviceSynchronize(') {
					fn_has_sync = true
					fn_async_any = false
					ptr_async_used.clear()
				}
				// Track error-branch headers, local allocations, aliases, and async GPU uses.
				inline_err_branch := is_cuda_error_branch_header(stmt)
				extract_cuda_alloc_ptrs_from_line(stmt, mut alloc_ptrs)
				track_cuda_ptr_alias(stmt, alloc_ptrs, mut ptr_aliases, mut ptr_async_used)
				saw_async_any, invalidated_sync := mark_cuda_async_taint(stmt, alloc_ptrs,
					ptr_aliases, mut ptr_async_used)
				if saw_async_any {
					fn_async_any = true
				}
				if invalidated_sync {
					fn_has_sync = false
				}
				if in_if_cond {
					if is_cuda_error_cond_text(stmt) {
						if_cond_is_err = true
					}
					next_pd, close_pos := scan_cuda_if_cond_parens(stmt, if_cond_parens)
					if_cond_parens = next_pd
					if close_pos == stmt.len - 1 {
						in_if_cond = false
						if if_cond_is_err {
							pending_err_branch = true
						}
						entry_now := clone_cuda_taint_state(ptr_async_used, fn_async_any,
							fn_has_sync)
						if if_cond_is_else_chain {
							pending_if_frame.entry = entry_now
							pending_if_active = true
						} else {
							pending_if_frame = IfBranchFrame{
								entry:  entry_now
								merged: clone_cuda_taint_state(ptr_async_used, fn_async_any,
									fn_has_sync)
							}
							pending_if_active = true
						}
						if_cond_is_err = false
						if_cond_is_else_chain = false
					} else if close_pos >= 0 {
						in_if_cond = false
						if_cond_is_err = false
						if_cond_is_else_chain = false
					}
				} else if is_cuda_if_header_only(stmt) {
					if inline_err_branch {
						pending_err_branch = true
					}
					entry_now := clone_cuda_taint_state(ptr_async_used, fn_async_any, fn_has_sync)
					if active_else_chain {
						pending_if_frame.entry = entry_now
					} else {
						pending_if_frame = IfBranchFrame{
							entry:  entry_now
							merged: clone_cuda_taint_state(ptr_async_used, fn_async_any,
								fn_has_sync)
						}
						pending_if_active = true
					}
				} else if stmt.starts_with('if(') || stmt.starts_with('if (') {
					lp := stmt.index('(') or { -1 }
					if lp >= 0 {
						next_pd, close_pos := scan_cuda_if_cond_parens(stmt[lp..], 0)
						if next_pd > 0 && close_pos < 0 {
							in_if_cond = true
							if_cond_parens = next_pd
							if_cond_is_err = is_cuda_error_cond_text(stmt)
							if_cond_is_else_chain = active_else_chain
						}
					}
				}
				if stmt.contains('cudaFree(') {
					arg := stmt.all_after('cudaFree(').all_before(')').trim_space()
					arg_key := normalize_cuda_ptr_expr(arg)
					root_key := resolve_ptr_alias(arg_key, ptr_aliases)
					is_ctx_init := arg == '0' || arg == 'nullptr' || arg == 'NULL'
					is_teardown := dtor_depth > 0 || lambda_cleanup_depth > 0
						|| cur_fn_name.contains('free') || cur_fn_name.contains('destroy')
						|| cur_fn_name.contains('cleanup') || cur_fn_name.contains('close')
						|| cur_fn_name.contains('teardown') || cur_fn_name.contains('release')
						|| cur_fn_name.contains('drain_retired')
						|| cur_fn_name.contains('es_free_') || cur_fn_name.contains('_free_on_dev')
						|| cur_fn_name.contains('retire_or_free')
					in_err_ctx := err_branch_depths.len > 0 || inline_err_branch
					is_local_alloc := (root_key in alloc_ptrs) || (in_err_ctx && alloc_ptrs.len > 0)
					is_untainted := !fn_async_any && !(root_key in ptr_async_used)
						&& !(arg_key in ptr_async_used)
					is_pre_launch_rollback := is_local_alloc && is_untainted
					if !is_ctx_init && !is_teardown && !fn_has_sync && !is_pre_launch_rollback {
						out << SafetyFinding{
							code:   'CUDA_UNSAFE_FREE'
							rel:    rel
							line:   line_no
							detail: 'cudaFree outside teardown helper without prior synchronize in function'
						}
					}
				}
				if brace_depth == 0 && stmt.starts_with('__device__')
					&& !stmt.contains('const ') && !stmt.contains('__constant__')
					&& stmt.contains('[') && stmt.contains(']') && !stmt.contains('(') {
					out << SafetyFinding{
						code:   'CUDA_DEVICE_SCRATCH'
						rel:    rel
						line:   line_no
						detail: 'non-const global __device__ mutable array risks cross-stream aliasing'
					}
				}
				if braceless_else_stmt && stmt.ends_with(';') {
					cur_state := clone_cuda_taint_state(ptr_async_used, fn_async_any, fn_has_sync)
					merged := if pending_if_frame.has_merged {
						merge_cuda_taint_state(pending_if_frame.merged, cur_state)
					} else {
						cur_state
					}
					ptr_async_used = merged.tainted.clone()
					fn_async_any = merged.async_any
					fn_has_sync = merged.has_sync
					pending_if_active = false
				}
			}
			continue
		}

		// Update approximate brace depth for non-CUDA files (and CUDA lines without code).
		for i := 0; i < trimmed.len; i++ {
			if trimmed[i] == `{` {
				brace_depth++
				if pending_ns {
					ns_brace_stack << brace_depth
					ns_depth = ns_brace_stack.len
					pending_ns = false
				}
				if pending_dtor {
					dtor_depth = brace_depth
					pending_dtor = false
				}
				if pending_cleanup_lambda {
					lambda_cleanup_depth = brace_depth
					pending_cleanup_lambda = false
				}
			} else if trimmed[i] == `}` && brace_depth > 0 {
				brace_depth--
				if ns_brace_stack.len > 0 && brace_depth < ns_brace_stack[ns_brace_stack.len - 1] {
					ns_brace_stack.pop()
					ns_depth = ns_brace_stack.len
				}
				if dtor_depth > 0 && brace_depth < dtor_depth {
					dtor_depth = -1
				}
				if lambda_cleanup_depth > 0 && brace_depth < lambda_cleanup_depth {
					lambda_cleanup_depth = -1
				}
				if err_branch_depths.len > 0
					&& brace_depth < err_branch_depths[err_branch_depths.len - 1] {
					err_branch_depths.pop()
				}
				if brace_depth <= ns_depth {
					mutex_locked = false
					lock_line = 0
					fn_has_sync = false
					fn_async_any = false
					alloc_ptrs.clear()
					ptr_async_used.clear()
					ptr_aliases.clear()
					err_branch_depths.clear()
					pending_err_branch = false
					if_branch_stack.clear()
					pending_if_active = false
					has_last_closed_if = false
				}
			}
		}
	}
	return out
}

fn run_safety_lint(repo_root string, explicit_files []string) int {
	clean_root := repo_root.trim_right('/')
	mut files := []string{}
	if explicit_files.len > 0 {
		for f in explicit_files {
			full := if f.starts_with('/') { f } else { '${clean_root}/${f}' }
			if os.is_file(full) {
				files << full
			}
		}
	} else {
		skip := corpus.default_skip_dirs()
		for sr in ['src', 'kernels'] {
			dir := '${clean_root}/${sr}'
			if os.is_dir(dir) {
				for f in corpus.walk_corpus(dir, skip) {
					if f.ends_with('.v') || f.ends_with('.cu') || f.ends_with('.cuh')
						|| f.ends_with('.c') || f.ends_with('.h') {
						files << f
					}
				}
			}
		}
	}
	prefix := clean_root + '/'
	io_ac := new_blocking_io_ac()
	io_ac_ref := &io_ac
	worker_hits := corpus.parallel_map[[]SafetyFinding](files, fn [prefix, io_ac_ref] (chunk []string) []SafetyFinding {
		mut hits := []SafetyFinding{}
		for f in chunk {
			mut mf := corpus.open_mapped_file(f) or { continue }
			if corpus.is_binary_buffer(mf.bytes()) {
				mf.close()
				continue
			}
			content := mf.bytes().bytestr()
			mf.close()
			rel := if f.starts_with(prefix) { f[prefix.len..] } else { f }
			hits << scan_safety_source_with_ac(rel, content, io_ac_ref)
		}
		return hits
	})
	mut all := []SafetyFinding{}
	for batch in worker_hits {
		all << batch
	}
	all.sort_with_compare(fn (a &SafetyFinding, b &SafetyFinding) int {
		if a.rel < b.rel {
			return -1
		}
		if a.rel > b.rel {
			return 1
		}
		return a.line - b.line
	})
	for f in all {
		eprintln('FAIL [${f.code}] ${f.rel}:${f.line}: ${f.detail}')
	}
	if all.len > 0 {
		eprintln('VERDICT: RED (${all.len} safety-lint finding(s) across ${files.len} files)')
		return 1
	}
	println('[PASS] safety-lint (0 findings across ${files.len} files)')
	return 0
}
