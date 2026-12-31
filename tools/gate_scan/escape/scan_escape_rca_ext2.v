module escape

import corpus
import os
import strings

// Gate S: l0_ref_flatten_svg_and_sel_ops
fn rca_ext_check_s(mut cache RcaRepoCache) bool {
	req := ['web/admin.js', 'src/server/prompt_assist/image_prompt_assist_ops.v',
		'src/server/prompt_assist/image_prompt_assist_plan.v']
	for r in req {
		if !cache.has_file(r) {
			eprintln('FAIL [l0_ref_flatten_svg_and_sel_ops] missing ${cache.root}/${r}')
			return false
		}
	}
	mut failed := false
	jc := cache.get_c('web/admin.js') or { '' }
	if fn_body := rca_extract_fn(jc, 'imgStudioComposeReferenceCanvas', true) {
		mut alias_line := ''
		for line in fn_body.split('\n') {
			if rca_line_has_const_assign(line, 'isBaseAlias') {
				alias_line = line
				break
			}
		}
		if alias_line.len == 0 || !alias_line.contains("refLow === 'l0'")
			|| !alias_line.contains("refLow === 'layer_base'") {
			eprintln("FAIL [l0_ref_flatten_svg_and_sel_ops] S1: imgStudioComposeReferenceCanvas isBaseAlias missing refLow === 'l0' or refLow === 'layer_base'")
			failed = true
		}
		if !fn_body.contains(r'/^l\d+$/') {
			eprintln(r'FAIL [l0_ref_flatten_svg_and_sel_ops] S1: imgStudioComposeReferenceCanvas missing /^l\d+$/ layer lookup')
			failed = true
		}
	} else {
		eprintln('FAIL [l0_ref_flatten_svg_and_sel_ops] escape_rca_scan extract-fn failed')
		failed = true
	}
	if fn_body := rca_extract_fn(jc, 'imgStudioFindLayerById', true) {
		if !fn_body.contains('.toLowerCase()') {
			eprintln('FAIL [l0_ref_flatten_svg_and_sel_ops] S2: imgStudioFindLayerById missing toLowerCase()')
			failed = true
		}
		for tok in ["'l0'", "'base'", "'original'", "'layer_base'"] {
			if !fn_body.contains(tok) {
				eprintln('FAIL [l0_ref_flatten_svg_and_sel_ops] S2: imgStudioFindLayerById missing alias ${tok}')
				failed = true
			}
		}
	} else {
		eprintln('FAIL [l0_ref_flatten_svg_and_sel_ops] escape_rca_scan extract-fn failed')
		failed = true
	}
	if fn_body := rca_extract_fn(jc, 'imgStudioExecuteEditorOps', true) {
		has_target_cond := fn_body.contains('!op.layer') && fn_body.contains('op.target')
			&& rca_has_assign_eq(fn_body, 'op.layer', 'op.target')
		if !has_target_cond {
			eprintln('FAIL [l0_ref_flatten_svg_and_sel_ops] S3: imgStudioExecuteEditorOps missing op.target -> op.layer normalization')
			failed = true
		}
		if !rca_has_assign_eq(fn_body, 'op.points', 'imgStudioFlattenPoints') {
			eprintln('FAIL [l0_ref_flatten_svg_and_sel_ops] S3: imgStudioExecuteEditorOps missing imgStudioFlattenPoints normalization')
			failed = true
		}
	} else {
		eprintln('FAIL [l0_ref_flatten_svg_and_sel_ops] escape_rca_scan extract-fn failed')
		failed = true
	}
	ops_c := cache.get_c('src/server/prompt_assist/image_prompt_assist_ops.v') or { '' }
	if rca_has_call(ops_c, 'diffusion.is_canonical_editor_op')
		|| rca_has_call(ops_c, 'ops.is_canonical_editor_op') {
		schema_raw := cache.get_raw('src/diffusion/ops/image_ops_schema.v') or { '' }
		if schema_raw.len == 0 || !rca_has_kv_literal(schema_raw, 'op:', "'svg'") {
			eprintln("FAIL [l0_ref_flatten_svg_and_sel_ops] S4: canonical image_ops_schema.v missing 'svg'")
			failed = true
		}
	} else {
		allow_list := rca_const_list(ops_c, 'prompt_assist_editor_op_allowlist', ']')
		if allow_list.len == 0 || !allow_list.contains("'svg'") {
			eprintln("FAIL [l0_ref_flatten_svg_and_sel_ops] S4: prompt_assist_editor_op_allowlist missing 'svg'")
			failed = true
		}
	}
	if !rca_has_call(ops_c, 'sanitize_prompt_assist_svg') {
		eprintln('FAIL [l0_ref_flatten_svg_and_sel_ops] S4: image_prompt_assist_ops.v missing sanitize_prompt_assist_svg() call')
		failed = true
	}
	plan_c := cache.get_c('src/server/prompt_assist/image_prompt_assist_plan.v') or { '' }
	if fn_body := rca_extract_fn(plan_c, 'normalize_plan_edit', false) {
		mut has_s5_regions := false
		mut has_s5_invert := false
		for line in fn_body.split('\n') {
			if line.contains('regions') && line.contains(':=') && line.contains('ctx.has_mask')
				&& line.contains('!input.has_sel_editor_ops') {
				has_s5_regions = true
			}
			if line.contains('raw_invert') && line.contains(':=') && line.contains('ctx.has_mask')
				&& line.contains('!input.has_sel_editor_ops') {
				has_s5_invert = true
			}
		}
		if !has_s5_regions {
			eprintln('FAIL [l0_ref_flatten_svg_and_sel_ops] S5: normalize_plan_edit regions stripping missing && !input.has_sel_editor_ops')
			failed = true
		}
		if !has_s5_invert {
			eprintln('FAIL [l0_ref_flatten_svg_and_sel_ops] S5: normalize_plan_edit invert_mask reset missing && !input.has_sel_editor_ops')
			failed = true
		}
	} else {
		eprintln('FAIL [l0_ref_flatten_svg_and_sel_ops] S5: normalize_plan_edit missing')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [l0_ref_flatten_svg_and_sel_ops]')
	return true
}

fn rca_is_service_token_match(line string) bool {
	for tok in ['bin/engine-synthesis', 'weight-keeper'] {
		mut pos := 0
		for pos < line.len {
			idx := line.index_after_(tok, pos)
			if idx < 0 {
				break
			}
			end := idx + tok.len
			if end >= line.len {
				return true
			}
			c := line[end]
			if !corpus.is_ident_char(c) && c != `.` && c != `-` {
				return true
			}
			pos = idx + 1
		}
	}
	return false
}

fn rca_sh_has_cmd_word(line string, word string) bool {
	mut pos := 0
	for pos < line.len {
		idx := line.index_after_(word, pos)
		if idx < 0 {
			return false
		}
		left_ok := idx == 0 || rca_is_blank(line[idx - 1]) || line[idx - 1] == `;`
			|| line[idx - 1] == `|` || line[idx - 1] == `&`
		end := idx + word.len
		right_ok := end >= line.len || rca_is_blank(line[end])
		if left_ok && right_ok {
			return true
		}
		pos = idx + 1
	}
	return false
}

fn rca_t_is_readonly_cmdsub_cmd(rest string, allow_copy bool) bool {
	cmds := ['sha256sum', 'sha256_file', 'md5sum', 'objdump', 'readlink', 'basename', 'dirname',
		'stat', 'file', 'ls']
	for cmd in cmds {
		if rest.starts_with(cmd) && rest.len > cmd.len && rca_is_blank(rest[cmd.len]) {
			return true
		}
	}
	if allow_copy && rest.starts_with('atomic_copy_verified')
		&& rest.len > 'atomic_copy_verified'.len
		&& rca_is_blank(rest['atomic_copy_verified'.len]) {
		return true
	}
	return false
}

fn rca_t_has_unquoted_procsub(s string) bool {
	mut in_sq := false
	mut in_dq := false
	for i := 0; i < s.len; i++ {
		c := s[i]
		if in_sq {
			if c == `'` {
				in_sq = false
			}
			continue
		}
		if c == `\\` && i + 1 < s.len {
			i++
			continue
		}
		if in_dq {
			if c == `"` {
				in_dq = false
			}
			continue
		}
		if c == `'` {
			in_sq = true
		} else if c == `"` {
			in_dq = true
		} else if (c == `<` || c == `>`) && i + 1 < s.len && s[i + 1] == `(` {
			return true
		}
	}
	return false
}

fn rca_t_strip_unquoted_comment(s string) string {
	mut in_sq := false
	mut in_dq := false
	for i := 0; i < s.len; i++ {
		c := s[i]
		if in_sq {
			if c == `'` {
				in_sq = false
			}
			continue
		}
		if c == `\\` && i + 1 < s.len {
			i++
			continue
		}
		if in_dq {
			if c == `"` {
				in_dq = false
			}
			continue
		}
		if c == `'` {
			in_sq = true
		} else if c == `"` {
			in_dq = true
		} else if c == `#` && (i == 0 || rca_is_blank(s[i - 1]) || s[i - 1] == `;`) {
			return s[..i]
		}
	}
	return s
}

// Validates that a $(...) body starting right after '$(' invokes an allowlisted
// helper with zero shell chaining or nested command substitution before its ')'.
fn rca_t_safe_cmdsub_body(s string, start int, allow_copy bool) (bool, int) {
	if !rca_t_is_readonly_cmdsub_cmd(s[start..], allow_copy) {
		return false, start
	}
	mut i := start
	mut in_sq := false
	mut in_dq := false
	for i < s.len {
		c := s[i]
		if in_sq {
			if c == `'` {
				in_sq = false
			}
			i++
			continue
		}
		if c == `\\` && i + 1 < s.len {
			i += 2
			continue
		}
		if in_dq {
			if c == `"` {
				in_dq = false
			} else if c == `\`` || (c == `$` && i + 1 < s.len && s[i + 1] == `(`) {
				return false, i
			}
			i++
			continue
		}
		if c == `'` {
			in_sq = true
		} else if c == `"` {
			in_dq = true
		} else if c == `)` {
			return true, i + 1
		} else if c == `(` || c == `;` || c == `|` || c == `&` || c == `\``
			|| (c == `$` && i + 1 < s.len && s[i + 1] == `(`) {
			return false, i
		}
		i++
	}
	return false, s.len
}

fn rca_t_is_safe_echo_fail_tail(s string) bool {
	t := s.trim_space()
	if !t.starts_with('|| { echo ') || !t.ends_with('}') {
		return false
	}
	after_or := t[2..].trim_space()
	cleaned := after_or.replace('2>&1', '').replace('1>&2', '').replace('>&2', '').replace('>&1', '')
	if cleaned.contains('\$(') || cleaned.contains('`') || cleaned.contains('&')
		|| cleaned.contains('|') || rca_t_has_unquoted_procsub(cleaned) {
		return false
	}
	inner := after_or[1..after_or.len - 1]
	for seg_raw in inner.split(';') {
		seg := seg_raw.trim_space()
		if seg.len == 0 || seg.starts_with('echo ') {
			continue
		}
		if seg == 'return' || seg.starts_with('return ') || seg.starts_with('return\t')
			|| seg == 'exit' || seg.starts_with('exit ') || seg.starts_with('exit\t') {
			continue
		}
		return false
	}
	return true
}

fn rca_t_is_unary_test(body string) bool {
	t := body.trim_space()
	for flag in ['-f ', '-e ', '-r ', '-x ', '-s ', '-d ', '-L ', '-n ', '-z '] {
		if t.starts_with(flag) {
			return true
		}
	}
	return false
}

// Returns true when every service token on the line sits strictly inside a
// [[ ... ]] equality/glob or unary comparison with no chaining and only
// allowlisted read-only $(...) command substitutions (plus optional
// `|| { echo ...; return/exit ...; }` failure tail).
fn rca_t_tokens_only_in_safe_test_expr(trimmed string) bool {
	mut pos := 0
	mut saw_safe_token := false
	for pos < trimmed.len {
		open_idx := trimmed.index_after_('[[', pos)
		if open_idx < 0 {
			tail_t := trimmed[pos..].trim_space()
			if tail_t.len == 0 || tail_t == '; then' || tail_t == '; do' {
				break
			}
			if rca_t_is_safe_echo_fail_tail(tail_t) {
				if rca_is_service_token_match(tail_t) {
					saw_safe_token = true
				}
				break
			}
			return false
		}
		left_ok := open_idx == 0 || rca_is_blank(trimmed[open_idx - 1])
			|| trimmed[open_idx - 1] == `;` || trimmed[open_idx - 1] == `|`
			|| trimmed[open_idx - 1] == `&` || trimmed[open_idx - 1] == `(`
		right_ok := open_idx + 2 < trimmed.len && rca_is_blank(trimmed[open_idx + 2])
		if !left_ok || !right_ok {
			if rca_is_service_token_match(trimmed[pos..open_idx + 2]) {
				return false
			}
			pos = open_idx + 2
			continue
		}
		if rca_is_service_token_match(trimmed[pos..open_idx]) {
			return false
		}
		body_start := open_idx + 2
		close_idx := trimmed.index_after_(']]', body_start)
		if close_idx < 0 || close_idx == body_start || !rca_is_blank(trimmed[close_idx - 1]) {
			return false
		}
		body := trimmed[body_start..close_idx]
		if rca_is_service_token_match(body) {
			if !body.contains('==') && !body.contains('!=') && !rca_t_is_unary_test(body) {
				return false
			}
			mut i := 0
			mut in_sq := false
			mut in_dq := false
			for i < body.len {
				c := body[i]
				if in_sq {
					if c == `'` {
						in_sq = false
					}
					i++
					continue
				}
				if c == `\\` && i + 1 < body.len {
					i += 2
					continue
				}
				if c == `$` && i + 1 < body.len && body[i + 1] == `(` {
					ok, next_i := rca_t_safe_cmdsub_body(body, i + 2, false)
					if !ok {
						return false
					}
					i = next_i
					continue
				}
				if c == `\`` {
					return false
				}
				if in_dq {
					if c == `"` {
						in_dq = false
					}
					i++
					continue
				}
				if c == `'` {
					in_sq = true
				} else if c == `"` {
					in_dq = true
				} else if c == `;` || c == `|` || c == `&`
					|| ((c == `<` || c == `>`) && i + 1 < body.len && body[i + 1] == `(`) {
					return false
				}
				i++
			}
			if in_sq || in_dq {
				return false
			}
			saw_safe_token = true
		}
		pos = close_idx + 2
	}
	return saw_safe_token
}

// Narrowly matches selftest FIFO-reader mocks that spoof argv[0] of
// `bash -c "cat ..."` via `exec -a weight-keeper` (never a weight-keeper binary).
fn rca_t_is_mock_exec_cat(trimmed string) bool {
	prefix := 'bash -c \'exec -a weight-keeper bash -c "cat '
	if !trimmed.starts_with(prefix) || trimmed.contains('bin/engine-synthesis') {
		return false
	}
	rest := trimmed[prefix.len..]
	if rca_is_service_token_match(rest) {
		return false
	}
	end_q := rest.index("'") or { return false }
	inner := rest[..end_q]
	if inner.contains(';') || inner.contains('|') || inner.contains('&') || inner.contains('`')
		|| inner.contains('\$(') {
		return false
	}
	tail := rca_t_strip_unquoted_comment(rest[end_q + 1..]).trim_right(' \t')
	if !tail.contains('</dev/null') || tail.contains(';') || tail.contains('|')
		|| tail.contains('&&') || tail.contains('`') || tail.contains('\$(')
		|| rca_t_has_unquoted_procsub(tail) {
		return false
	}
	tail_no_amp := if tail.ends_with('&') { tail[..tail.len - 1] } else { tail }
	if tail_no_amp.contains('&') {
		return false
	}
	return true
}

pub fn rca_t_skip_line(trimmed string) bool {
	if trimmed.starts_with('--') {
		mut k := 2
		for k < trimmed.len
			&& ((trimmed[k] >= `a` && trimmed[k] <= `z`) || corpus.is_digit(trimmed[k]) || trimmed[k] == `-`) {
			k++
		}
		if k > 2 && (k >= trimmed.len || rca_is_blank(trimmed[k])) {
			return true
		}
		// Multi-branch --flag|--other=*) case pattern arm with no command body on the same line.
		if !trimmed.contains(' ') && !trimmed.contains('\t') && !trimmed.contains('\$(')
			&& !trimmed.contains('`') {
			if rp := trimmed.last_index(')') {
				before := trimmed[..rp]
				after := rca_t_strip_unquoted_comment(trimmed[rp + 1..]).trim_space()
				if !before.contains(';') && !before.contains('&') && !before.contains('(')
					&& !before.contains(')') && (after.len == 0 || after == ';;' || after == ':;;'
					|| (after.starts_with(':') && after[1..].trim_left(' \t') == ';;')) {
					return true
				}
			}
		}
	}
	if trimmed.len > 0 && (trimmed[0] == `"` || trimmed[0] == `'` || trimmed[0] == `*`) {
		if rp := trimmed.last_index(')') {
			after := rca_t_strip_unquoted_comment(trimmed[rp + 1..]).trim_space()
			if after == ';;' || after == ':;;'
				|| (after.starts_with(':') && after[1..].trim_left(' \t') == ';;') {
				return true
			}
		}
	}
	// re_skip_prefix
	prefixes := ['local ', 'local\t', 'export ', 'export\t', 'echo ', 'echo\t', 'printf ', 'printf\t',
		'cat ', 'cat\t', 'grep ', 'grep\t', 'awk ', 'awk\t', 'sed ', 'sed\t', 'sha256sum ', 'sha256sum\t',
		'sha256_file ', 'sha256_file\t', 'atomic_copy_verified ', 'atomic_copy_verified\t',
		'if atomic_copy_verified ', 'if ! atomic_copy_verified ', '! atomic_copy_verified ', 'cp ',
		'cp\t', 'mv ', 'mv\t', 'chmod ', 'chmod\t', 'find ', 'find\t', 'test ', 'test\t', 'rm ',
		'rm\t', 'pgrep ', 'pgrep\t', 'ps ', 'ps\t', 'objdump ', 'objdump\t', 'readlink ', 'readlink\t',
		'make ', 'make\t', 'assert_', 'usage', '-h|--help', '--help']
	for p in prefixes {
		if trimmed.starts_with(p) {
			return true
		}
	}
	// [A-Z_][A-Z0-9_]*=
	if trimmed.len > 1 && ((trimmed[0] >= `A` && trimmed[0] <= `Z`) || trimmed[0] == `_`) {
		mut k := 1
		for k < trimmed.len
			&& ((trimmed[k] >= `A` && trimmed[k] <= `Z`) || corpus.is_digit(trimmed[k]) || trimmed[k] == `_`) {
			k++
		}
		if k < trimmed.len && trimmed[k] == `=` {
			return true
		}
	}
	// re_cmdsub: ^[a-z_][a-z0-9_]*="\$\((sha256sum|sha256_file|md5sum|objdump|readlink|basename|dirname|stat|file|ls|atomic_copy_verified)[[:blank:]]+
	if trimmed.len > 4 && ((trimmed[0] >= `a` && trimmed[0] <= `z`) || trimmed[0] == `_`) {
		mut k := 1
		for k < trimmed.len
			&& ((trimmed[k] >= `a` && trimmed[k] <= `z`) || corpus.is_digit(trimmed[k]) || trimmed[k] == `_`) {
			k++
		}
		if rca_starts_at(trimmed, k, '="\$(') {
			ok, end_idx := rca_t_safe_cmdsub_body(trimmed, k + 4, true)
			if ok && !rca_is_service_token_match(trimmed[end_idx..]) {
				return true
			}
		}
	}
	if rca_t_tokens_only_in_safe_test_expr(trimmed) {
		return true
	}
	if rca_t_is_mock_exec_cat(trimmed) {
		return true
	}
	if trimmed.starts_with('wait_neg_exec ') && !trimmed.contains('bin/engine-synthesis')
		&& !trimmed.contains(';') && !trimmed.contains('&') && !trimmed.contains('`')
		&& !trimmed.contains('\$(') && !rca_t_has_unquoted_procsub(trimmed)
		&& !trimmed.replace('||', '').contains('|') {
		if or_idx := trimmed.index('||') {
			if !rca_is_service_token_match(trimmed[or_idx + 2..]) {
				return true
			}
		} else {
			return true
		}
	}
	// re_logfile / re_logref
	has_logfile := trimmed.contains('engine-synthesis.log')
		|| trimmed.contains('engine-synthesis.pid') || trimmed.contains('engine-synthesis.sock')
		|| trimmed.contains('engine-synthesis.tmp') || trimmed.contains('weight-keeper.log')
		|| trimmed.contains('weight-keeper.pid') || trimmed.contains('weight-keeper.sock')
		|| trimmed.contains('weight-keeper.tmp')
	if has_logfile {
		if !trimmed.contains('/bin/engine-synthesis') {
			return true
		}
		// check -flags ... logfile
		if idx := trimmed.index('-') {
			if idx + 1 < trimmed.len && rca_is_alpha(trimmed[idx + 1]) {
				return true
			}
		}
	}
	if (trimmed.contains('"engine-synthesis"') || trimmed.contains('"weight-keeper"'))
		&& (trimmed.contains('==') || trimmed.contains('!=')) {
		return true
	}
	return false
}

fn rca_collect_scripts_sh(repo_root string) []string {
	scripts_dir := '${repo_root}/scripts'
	if !os.is_dir(scripts_dir) {
		return []string{}
	}
	all := corpus.walk_corpus(scripts_dir, corpus.default_skip_dirs())
	gates_prefix := '${scripts_dir}/gates/'
	check_prefix := '${scripts_dir}/check_'
	rs_helpers := '${scripts_dir}/lib/gate_helpers/runtime_safety_helpers.sh'
	mut out := []string{cap: all.len}
	for f in all {
		if !f.ends_with('.sh') {
			continue
		}
		if f.starts_with(gates_prefix) || f.starts_with(check_prefix) || f == rs_helpers {
			continue
		}
		out << f
	}
	out.sort()
	return out
}

// Gate T: no_agent_owned_service_tasks
fn rca_ext_check_t(mut cache RcaRepoCache, sh_files []string) bool {
	mut fails := 0
	agents := cache.get_raw('AGENTS.md') or { '' }
	if !agents.contains('NO-AGENT-OWNED-SERVICE-TASKS') {
		eprintln('  [T] AGENTS.md missing NO-AGENT-OWNED-SERVICE-TASKS (Rule 45)')
		fails++
	}
	review := cache.get_raw('.agents/rules/orchestrator-review.md') or { '' }
	if !review.contains('NO-AGENT-OWNED-SERVICE-TASKS') {
		eprintln('  [T] .agents/rules/orchestrator-review.md missing NO-AGENT-OWNED-SERVICE-TASKS')
		fails++
	}
	if promote_raw := cache.get_raw('scripts/promote_prod.sh') {
		le_body := rca_launch_engine_body(promote_raw)
		if !le_body.contains('setsid nohup') || !le_body.contains('</dev/null')
			|| !le_body.contains('disown') {
			eprintln('  [T] scripts/promote_prod.sh launch_engine() must use setsid nohup, </dev/null, and disown')
			fails++
		}
	}
	prefix := cache.root + '/'
	worker_hits := corpus.parallel_map[[]string](sh_files, fn [prefix] (chunk []string) []string {
		mut bad := []string{}
		for sh_file in chunk {
			mut mf := corpus.open_mapped_file(sh_file) or { continue }
			bytes := mf.bytes()
			raw := unsafe { tos(bytes.data, bytes.len) }
			if !raw.contains('bin/engine-synthesis') && !raw.contains('weight-keeper') {
				mf.close()
				continue
			}
			rel := if sh_file.starts_with(prefix) { sh_file[prefix.len..] } else { sh_file }
			mut file_bad := strings.new_builder(128)
			mut lineno := 0
			for line_raw in raw.split('\n') {
				lineno++
				line := line_raw.trim_right('\r')
				trimmed := line.trim_left(' \t')
				if trimmed.len == 0 || trimmed[0] == `#` {
					continue
				}
				if !rca_is_service_token_match(trimmed) {
					continue
				}
				if rca_t_skip_line(trimmed) {
					continue
				}
				ends_amp := trimmed.trim_right(' \t').ends_with('&')
				if !rca_sh_has_cmd_word(trimmed, 'setsid')
					|| !rca_sh_has_cmd_word(trimmed, 'nohup')
					|| !trimmed.contains('</dev/null') || !ends_amp {
					file_bad.write_string('  [T] non-detached service launch in ${rel}:${lineno}: ${trimmed}\n')
				}
			}
			mf.close()
			if file_bad.len > 0 {
				bad << file_bad.str()
			}
		}
		return bad
	})
	for batch in worker_hits {
		for msg in batch {
			eprint(msg)
			fails++
		}
	}
	if fails > 0 {
		eprintln('FAIL [no_agent_owned_service_tasks]: ${fails} violation(s)')
		return false
	}
	println('PASS [no_agent_owned_service_tasks]')
	return true
}

fn rca_has_systemctl_restart_or_stop(code string) bool {
	mut pos := 0
	for pos < code.len {
		idx := code.index_after_('systemctl', pos)
		if idx < 0 {
			return false
		}
		mut k := idx + 9
		mut sp := 0
		for k < code.len && rca_is_ws(code[k]) {
			sp++
			k++
		}
		if sp >= 1 {
			for verb in ['restart', 'stop'] {
				if rca_starts_at(code, k, verb) {
					end := k + verb.len
					if end >= code.len || !corpus.is_ident_char(code[end]) {
						return true
					}
				}
			}
		}
		pos = idx + 1
	}
	return false
}

// Gate U: verify_target_and_no_remote_deploy_in_repo
fn rca_ext_check_u(mut cache RcaRepoCache, sh_files []string) bool {
	mut fails := 0
	agents := cache.get_raw('AGENTS.md') or { '' }
	if !agents.contains('VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK') {
		eprintln('  [U] AGENTS.md missing VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK (Rule 46)')
		fails++
	}
	review := cache.get_raw('.agents/rules/orchestrator-review.md') or { '' }
	if !review.contains('VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK') {
		eprintln('  [U] .agents/rules/orchestrator-review.md missing VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK')
		fails++
	}
	prefix := cache.root + '/'
	worker_hits := corpus.parallel_map[[]string](sh_files, fn [prefix] (chunk []string) []string {
		mut bad := []string{}
		for sh_file in chunk {
			mut mf := corpus.open_mapped_file(sh_file) or { continue }
			bytes := mf.bytes()
			raw := unsafe { tos(bytes.data, bytes.len) }
			if !raw.contains('systemctl') {
				mf.close()
				continue
			}
			code := rca_strip_hash_lines_bytes(bytes)
			mf.close()
			has_remote := rca_has_word(code, 'ssh') || rca_has_word(code, 'scp')
				|| rca_has_word(code, 'rsync')
			if has_remote && rca_has_systemctl_restart_or_stop(code) {
				rel := if sh_file.starts_with(prefix) { sh_file[prefix.len..] } else { sh_file }
				bad << rel
			}
		}
		return bad
	})
	for batch in worker_hits {
		for rel in batch {
			eprintln('  [U] committed remote deploy script forbidden in ${rel}')
			fails++
		}
	}
	if fails > 0 {
		eprintln('FAIL [verify_target_and_no_remote_deploy_in_repo]: ${fails} violation(s)')
		return false
	}
	println('PASS [verify_target_and_no_remote_deploy_in_repo]')
	return true
}

// Gate V: agent_surface_dom_and_wire_contract
fn rca_ext_check_v(mut cache RcaRepoCache) bool {
	mut failed := false
	agents := cache.get_raw('AGENTS.md') or { '' }
	if !agents.contains('NEW-SURFACE-CONTRACT-AND-STRESS-TEST') {
		eprintln('  [V] AGENTS.md missing NEW-SURFACE-CONTRACT-AND-STRESS-TEST (Rule 47)')
		failed = true
	}
	review := cache.get_raw('.agents/rules/orchestrator-review.md') or { '' }
	if !review.contains('NEW-SURFACE-CONTRACT-AND-STRESS-TEST') {
		eprintln('  [V] .agents/rules/orchestrator-review.md missing NEW-SURFACE-CONTRACT-AND-STRESS-TEST')
		failed = true
	}
	if !cache.has_file('web/admin.js') || !cache.has_file('web/admin.html') {
		eprintln('  [V] missing web/admin.js or web/admin.html')
		failed = true
	} else {
		jc := cache.get_c('web/admin.js') or { '' }
		hc := cache.get_html('web/admin.html') or { '' }
		if fn_body := rca_extract_fn(jc, 'imgStudioAgentHandleUiAction', true) {
			ids := rca_dom_ids(fn_body)
			if ids.len == 0 {
				eprintln('  [V] imgStudioAgentHandleUiAction yielded zero DOM IDs to check')
				failed = true
			} else {
				for id in ids {
					if !hc.contains('id="${id}"') {
						eprintln('  [V] imgStudioAgentHandleUiAction references missing DOM id="${id}" in web/admin.html')
						failed = true
					}
				}
			}
		} else {
			eprintln('  [V] web/admin.js missing function imgStudioAgentHandleUiAction')
			failed = true
		}
	}
	if !cache.has_file('src/server/image_agent/image_agent_session.v') {
		eprintln('  [V] missing src/server/image_agent/image_agent_session.v')
		failed = true
	} else {
		sc := cache.get_c('src/server/image_agent/image_agent_session.v') or { '' }
		mut sse_has_kind := false
		for line in sc.split('\n') {
			if (line.contains('write_agent_sse_event(') || line.contains('emit_agent_sse_checked('))
				&& line.contains("'staged_layer'") && line.contains('"kind":') {
				sse_has_kind = true
				break
			}
		}
		if !sse_has_kind {
			eprintln('  [V] image_agent_session.v staged_layer SSE event missing "kind":')
			failed = true
		}
		mut commit_ok := false
		if commit_fn := rca_extract_fn(sc, 'handle_image_agent_commit', false) {
			for line in commit_fn.split('\n') {
				if line.contains('image_json_resp(.ok') && line.contains('"kind":') {
					commit_ok = true
					break
				}
			}
		}
		if !commit_ok {
			eprintln('  [V] image_agent_session.v handle_image_agent_commit ok response missing "kind":')
			failed = true
		}
	}
	if failed {
		eprintln('FAIL [agent_surface_dom_and_wire_contract]: 1 violation(s)')
		return false
	}
	println('PASS [agent_surface_dom_and_wire_contract]')
	return true
}

// Gate W: exl3_dequant_cache_vram_guard
fn rca_ext_check_w(mut cache RcaRepoCache) bool {
	if !cache.has_file('src/diffusion/core/exl3_linear.v')
		|| !cache.has_file('src/diffusion/gpu_weights/gpu_runner.v') {
		eprintln('FAIL [exl3_dequant_cache_vram_guard] missing ${cache.root}/src/diffusion/core/exl3_linear.v or ${cache.root}/src/diffusion/gpu_weights/gpu_runner.v')
		return false
	}
	mut failed := false
	ec := cache.get_c('src/diffusion/core/exl3_linear.v') or { '' }
	min_free := rca_const_value(ec, 'exl3_dequant_cache_min_free_vram_bytes')
	if min_free < i64(8589934592) {
		eprintln('  [W] exl3_linear.v exl3_dequant_cache_min_free_vram_bytes must be >= 8589934592 (8 GiB), got ${min_free}')
		failed = true
	}
	max_bytes := rca_const_value(ec, 'exl3_dequant_cache_max_bytes')
	if max_bytes <= 0 || max_bytes > i64(4294967296) {
		eprintln('  [W] exl3_linear.v exl3_dequant_cache_max_bytes must be in (0, 4294967296] (<= 4 GiB), got ${max_bytes}')
		failed = true
	}
	if can_fit_fn := rca_extract_fn(ec, 'exl3_dequant_cache_can_fit', false) {
		if !can_fit_fn.contains('current_cached_bytes')
			|| !can_fit_fn.contains('exl3_dequant_cache_max_bytes') {
			eprintln('  [W] exl3_dequant_cache_can_fit must check current_cached_bytes against exl3_dequant_cache_max_bytes')
			failed = true
		}
		if !can_fit_fn.contains('free_vram_bytes')
			|| !can_fit_fn.contains('exl3_dequant_cache_min_free_vram_bytes') {
			eprintln('  [W] exl3_dequant_cache_can_fit must check free_vram_bytes against exl3_dequant_cache_min_free_vram_bytes')
			failed = true
		}
	} else {
		eprintln('  [W] exl3_linear.v missing fn exl3_dequant_cache_can_fit()')
		failed = true
	}
	rc := cache.get_c('src/diffusion/gpu_weights/gpu_runner.v') or { '' }
	if cache_fn := rca_extract_fn(rc, 'exl3_get_or_cache_had_bf16', false) {
		if !cache_fn.contains('current_cached_bytes') || !cache_fn.contains("'__exl3_had_bf16__:'") {
			eprintln("  [W] gpu_runner.v must accumulate current_cached_bytes for '__exl3_had_bf16__:'")
			failed = true
		}
		if !cache_fn.contains('exl3_dequant_cache_can_fit(free_b, current_cached_bytes,') {
			eprintln('  [W] gpu_runner.v must call exl3_dequant_cache_can_fit(free_b, current_cached_bytes,')
			failed = true
		}
	} else {
		eprintln('  [W] gpu_runner.v missing fn exl3_get_or_cache_had_bf16()')
		failed = true
	}
	if failed {
		eprintln('FAIL [exl3_dequant_cache_vram_guard]: 1 violation(s)')
		return false
	}
	println('PASS [exl3_dequant_cache_vram_guard]')
	return true
}

fn rca_has_hardcoded_max_turns(js string) bool {
	for tok in ['max_turns', 'maxTurns'] {
		mut pos := 0
		for pos < js.len {
			idx := js.index_after_(tok, pos)
			if idx < 0 {
				break
			}
			mut k := idx + tok.len
			for k < js.len && rca_is_ws(js[k]) {
				k++
			}
			if k < js.len && js[k] == `:` {
				k++
				for k < js.len && rca_is_ws(js[k]) {
					k++
				}
				if k < js.len && js[k] >= `1` && js[k] <= `9` {
					return true
				}
			}
			pos = idx + 1
		}
	}
	return false
}

fn rca_has_if_exec_out_ok(line string) bool {
	mut pos := 0
	for pos < line.len {
		idx := line.index_after_('if', pos)
		if idx < 0 {
			return false
		}
		mut k := idx + 2
		mut sp := 0
		for k < line.len && rca_is_blank(line[k]) {
			sp++
			k++
		}
		if sp >= 1 && rca_starts_at(line, k, 'exec_out.ok') {
			k += 'exec_out.ok'.len
			for k < line.len && rca_is_blank(line[k]) {
				k++
			}
			if k < line.len && line[k] == `{` {
				return true
			}
		}
		pos = idx + 1
	}
	return false
}

// Gate X: prod_bug_escape_regressions
fn rca_ext_check_x(mut cache RcaRepoCache) bool {
	req := ['web/admin.js', 'src/diffusion/engine/engine_wiring.v',
		'src/server/image_agent/image_agent_session.v', 'src/cognition/parser/stream_parser.v']
	for r in req {
		if !cache.has_file(r) {
			eprintln('FAIL [prod_bug_escape_regressions] missing ${cache.root}/${r}')
			return false
		}
	}
	mut failed := false
	// X1
	jc := cache.get_c('web/admin.js') or { '' }
	if rca_has_hardcoded_max_turns(jc) {
		eprintln('  [X1] web/admin.js contains hardcoded non-zero max_turns/maxTurns cap')
		failed = true
	}
	// X2
	ew_c := cache.get_c('src/diffusion/engine/engine_wiring.v') or { '' }
	if fn_body := rca_extract_fn(ew_c, 'free_active_gpu_runtimes', false) {
		mut det_q := false
		mut det_m := false
		mut fq := 0
		mut fm := 0
		mut x2_bad := false
		for line in fn_body.split('\n') {
			if line.contains('detach_runtime_stream(') && line.contains('active_qwen_rt') {
				det_q = true
			}
			if line.contains('detach_runtime_stream(') && line.contains('active_multi_rt') {
				det_m = true
			}
			if line.contains('active_qwen_rt.free()') {
				fq++
				if !det_q {
					x2_bad = true
				}
			}
			if line.contains('active_multi_rt.free()') {
				fm++
				if !det_m {
					x2_bad = true
				}
			}
		}
		if x2_bad || fq + fm == 0 {
			eprintln('  [X2] free_active_gpu_runtimes calls active_{qwen,multi}_rt.free() without detach_runtime_stream(')
			failed = true
		}
	} else {
		eprintln('  [X2] engine_wiring.v missing fn free_active_gpu_runtimes')
		failed = true
	}
	// X3
	sc := cache.get_c('src/server/image_agent/image_agent_session.v') or { '' }
	mut x3_n := 0
	mut x3_bad := false
	mut x3_prev := ''
	for line in sc.split('\n') {
		trimmed := line.trim_left(' \t')
		if trimmed.len == 0 {
			continue
		}
		if trimmed.contains('record_agent_mutating_call_fingerprint(') {
			x3_n++
			if !rca_has_if_exec_out_ok(x3_prev) && !rca_has_if_exec_out_ok(trimmed) {
				x3_bad = true
			}
		}
		x3_prev = trimmed
	}
	if x3_bad || x3_n == 0 {
		eprintln('  [X3] image_agent_session.v record_agent_mutating_call_fingerprint not guarded by if exec_out.ok')
		failed = true
	}
	// X4
	mut x4_name := 'build_agent_upstream_request_json_for_choice'
	mut x4_body := ''
	if fb := rca_extract_fn(sc, 'build_agent_upstream_request_json_for_choice', false) {
		x4_body = fb
	} else if fb := rca_extract_fn(sc, 'build_agent_upstream_request_json_ex', false) {
		x4_name = 'build_agent_upstream_request_json_ex'
		x4_body = fb
	}
	if x4_body.len > 0 {
		if !x4_body.contains('"reasoning_content"') {
			eprintln('  [X4] ${x4_name} missing reasoning_content')
			failed = true
		}
	} else {
		eprintln('  [X4] image_agent_session.v missing fn build_agent_upstream_request_json_for_choice')
		failed = true
	}
	// X5
	agent_files := rca_list_dir_matching('${cache.root}/src/server/image_agent', 'image_agent_', '.v', '')
	if agent_files.len == 0 {
		eprintln('  [X5] no src/server/image_agent/image_agent_*.v files found')
		failed = true
	} else {
		for af in agent_files {
			mut mf := corpus.open_mapped_file(af) or { continue }
			ac := rca_strip_c_bytes(mf.bytes(), false)
			mf.close()
			if ac.contains('diffusion_budget_exhausted')
				|| ac.contains('image_agent_max_diffusion_calls') {
				eprintln('  [X5] ${os.base(af)} contains forbidden diffusion budget symbol')
				failed = true
			}
		}
	}
	// X6
	sp_c := cache.get_c('src/cognition/parser/stream_parser.v') or { '' }
	if fn_body := rca_extract_fn(sp_c, 'drain_mistral_v15_tool', false) {
		mut x6_leak := false
		for line in fn_body.split('\n') {
			if line.contains('content:') && line.contains('[TOOL_CALLS]') {
				x6_leak = true
			}
		}
		if x6_leak {
			eprintln('  [X6] drain_mistral_v15_tool leaks raw [TOOL_CALLS] into content (must fail closed)')
			failed = true
		}
		if !fn_body.contains('is_valid_mistral_v15_tool_name') {
			eprintln('  [X6] drain_mistral_v15_tool must validate Mistral tool names (malformed header suppression)')
			failed = true
		}
	} else {
		eprintln('  [X6] stream_parser.v missing fn drain_mistral_v15_tool')
		failed = true
	}
	if failed {
		eprintln('FAIL [prod_bug_escape_regressions]: 1 violation(s)')
		return false
	}
	println('PASS [prod_bug_escape_regressions]')
	return true
}
