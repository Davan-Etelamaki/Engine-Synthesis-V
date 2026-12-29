// AST/token visibility-downgrade detector comparing working-tree V files under src/
// against git HEAD. Emits hard severity:'error' diagnostics whenever any pub fn,
// pub method, pub struct, pub enum, pub const, or pub type becomes private.
module checks

import model
import os
import time

pub const check_visibility_downgrade = 'visibility-downgrade'
pub const check_orphan_private_fn = 'orphan-private-fn'

pub struct VVisibilityDecl {
pub mut:
	key    string // e.g. 'fn:foo', 'method:Foo.bar', 'struct:Foo', 'enum:Bar', 'type:Baz', 'const:my_const'
	kind   string // 'fn' | 'method' | 'struct' | 'enum' | 'type' | 'const'
	name   string
	is_pub bool
	line   int
}

// extract_v_visibility_decls tokenizes top-level V declarations (skipping comments
// and string literals) and records pub vs private visibility for fn, method, struct,
// enum, type, and const (both single-line and grouped const blocks).
pub fn extract_v_visibility_decls(content string) []VVisibilityDecl {
	mut out := []VVisibilityDecl{}
	lines := content.split_into_lines()
	mut in_block_comment := false
	mut in_const_block := false
	mut const_block_pub := false
	mut brace_depth := 0
	for idx, raw in lines {
		line_no := idx + 1
		// Strip block comments and line comments outside strings.
		clean, next_in_block := strip_comments_stateful(raw, in_block_comment)
		in_block_comment = next_in_block
		tr := clean.trim_space()
		if tr.len == 0 {
			continue
		}
		// Skip attribute lines.
		if tr.starts_with('@[') {
			continue
		}
		if in_const_block {
			if tr.starts_with(')') {
				in_const_block = false
				const_block_pub = false
				continue
			}
			// Constant entry inside const (...) block: `name = expr`
			if eq := tr.index('=') {
				lhs := tr[..eq].trim_space()
				if is_ident_like_tool(lhs) {
					out << VVisibilityDecl{
						key:    'const:${lhs}'
						kind:   'const'
						name:   lhs
						is_pub: const_block_pub
						line:   line_no
					}
				}
			}
			continue
		}
		if brace_depth == 0 {
			mut is_pub := false
			mut rest := tr
			if tr.starts_with('pub ') {
				is_pub = true
				rest = tr[4..].trim_space()
			}
			if rest.starts_with('fn ') {
				sig := rest[3..].trim_space()
				if sig.starts_with('(') {
					// Method: `(mut r &Foo) bar(` or `(r Foo) bar(`
					if close_p := sig.index(')') {
						recv_slice := sig[1..close_p].trim_space()
						recv_type := extract_receiver_type_name(recv_slice)
						after := sig[close_p + 1..].trim_space()
						mname := after.all_before('(').all_before('[').trim_space()
						if recv_type.len > 0 && is_ident_like_tool(mname) {
							out << VVisibilityDecl{
								key:    'method:${recv_type}.${mname}'
								kind:   'method'
								name:   '${recv_type}.${mname}'
								is_pub: is_pub
								line:   line_no
							}
						}
					}
				} else {
					fname := sig.all_before('(').all_before('[').trim_space()
					if is_ident_like_tool(fname) {
						out << VVisibilityDecl{
							key:    'fn:${fname}'
							kind:   'fn'
							name:   fname
							is_pub: is_pub
							line:   line_no
						}
					}
				}
			} else if rest.starts_with('struct ') {
				sname := rest[7..].trim_space().all_before('{').all_before(' ').all_before('[').trim_space()
				if is_ident_like_tool(sname) {
					out << VVisibilityDecl{
						key:    'struct:${sname}'
						kind:   'struct'
						name:   sname
						is_pub: is_pub
						line:   line_no
					}
				}
			} else if rest.starts_with('enum ') {
				ename := rest[5..].trim_space().all_before('{').all_before(' ').trim_space()
				if is_ident_like_tool(ename) {
					out << VVisibilityDecl{
						key:    'enum:${ename}'
						kind:   'enum'
						name:   ename
						is_pub: is_pub
						line:   line_no
					}
				}
			} else if rest.starts_with('type ') {
				tname := rest[5..].trim_space().all_before('=').all_before(' ').all_before('[').trim_space()
				if is_ident_like_tool(tname) {
					out << VVisibilityDecl{
						key:    'type:${tname}'
						kind:   'type'
						name:   tname
						is_pub: is_pub
						line:   line_no
					}
				}
			} else if rest.starts_with('interface ') {
				iname := rest[10..].trim_space().all_before('{').all_before(' ').all_before('[').trim_space()
				if is_ident_like_tool(iname) {
					out << VVisibilityDecl{
						key:    'interface:${iname}'
						kind:   'interface'
						name:   iname
						is_pub: is_pub
						line:   line_no
					}
				}
			} else if rest.starts_with('const ') {
				cs := rest[6..].trim_space()
				if cs.starts_with('(') {
					in_const_block = true
					const_block_pub = is_pub
					continue
				}
				if eq := cs.index('=') {
					cname := cs[..eq].trim_space()
					if is_ident_like_tool(cname) {
						out << VVisibilityDecl{
							key:    'const:${cname}'
							kind:   'const'
							name:   cname
							is_pub: is_pub
							line:   line_no
						}
					}
				}
			}
		}
		brace_depth += net_brace_delta_outside_strings(clean)
		if brace_depth < 0 {
			brace_depth = 0
		}
	}
	return out
}

fn extract_receiver_type_name(recv_slice string) string {
	parts := recv_slice.fields()
	if parts.len == 0 {
		return ''
	}
	last := parts[parts.len - 1]
	return last.trim_left('&*').all_before('[').trim_space()
}

pub fn strip_comments_stateful(line string, in_block_init bool) (string, bool) {
	mut in_block := in_block_init
	mut out := []u8{cap: line.len}
	mut i := 0
	mut in_str := u8(0)
	for i < line.len {
		if in_block {
			if i + 1 < line.len && line[i] == `*` && line[i + 1] == `/` {
				in_block = false
				i += 2
			} else {
				i++
			}
			continue
		}
		c := line[i]
		if in_str != 0 {
			out << c
			if c == `\\` && i + 1 < line.len {
				out << line[i + 1]
				i += 2
				continue
			}
			if c == in_str {
				in_str = 0
			}
			i++
			continue
		}
		if c == `/` && i + 1 < line.len && line[i + 1] == `/` {
			break
		}
		if c == `/` && i + 1 < line.len && line[i + 1] == `*` {
			in_block = true
			i += 2
			continue
		}
		if c == `'` || c == `"` {
			in_str = c
		}
		out << c
		i++
	}
	return out.bytestr(), in_block
}

// compare_visibility_downgrades flags every declaration that was `pub` in `head_src`
// and is now present WITHOUT `pub` in `work_src`.
pub fn compare_visibility_downgrades(head_src string, work_src string, rel_path string) []model.CheckDiagnostic {
	head_decls := extract_v_visibility_decls(head_src)
	work_decls := extract_v_visibility_decls(work_src)
	mut head_pub := map[string]VVisibilityDecl{}
	for d in head_decls {
		if d.is_pub {
			head_pub[d.key] = d
		}
	}
	mut out := []model.CheckDiagnostic{}
	mut seen := map[string]bool{}
	for wd in work_decls {
		if wd.is_pub {
			continue
		}
		if hd := head_pub[wd.key] {
			if wd.key in seen {
				continue
			}
			seen[wd.key] = true
			out << model.CheckDiagnostic{
				check_id: check_visibility_downgrade
				severity: 'error'
				category: 'flow'
				file:     rel_path
				line:     wd.line
				fn_id:    wd.key
				message:  'visibility downgraded: `pub ${hd.kind} ${hd.name}` in HEAD is now private `${wd.kind} ${wd.name}`'
			}
		}
	}
	return out
}

// read_git_head_blobs_batch reads multiple HEAD:<rel> blobs in a single `git cat-file --batch`
// invocation to avoid spawning one git subprocess per modified file.
// Fails closed on non-zero git exit status or truncated batch framing.
pub fn read_git_head_blobs_batch(repo_root string, rels []string) !map[string]string {
	mut result := map[string]string{}
	if rels.len == 0 {
		return result
	}
	mut p := os.new_process('git')
	p.set_args(['-C', repo_root, 'cat-file', '--batch'])
	p.set_redirect_stdio()
	p.run()
	mut req := ''
	for rel in rels {
		req += 'HEAD:${rel}\n'
	}
	p.stdin_write(req)
	os.fd_close(p.stdio_fd[0])
	p.stdio_fd[0] = -1
	raw := p.stdout_slurp()
	err_out := p.stderr_slurp()
	p.wait()
	rc := p.code
	p.close()
	if rc != 0 {
		return error('git cat-file --batch failed (rc=${rc}): ${err_out.trim_space()}')
	}
	mut pos := 0
	for rel in rels {
		nl := raw.index_after('\n', pos) or {
			return error('truncated git cat-file --batch header for ${rel}')
		}
		header := raw[pos..nl].trim_space()
		pos = nl + 1
		if header.ends_with(' missing') {
			continue
		}
		if header.len == 0 {
			return error('empty git cat-file --batch header for ${rel}')
		}
		parts := header.split(' ')
		if parts.len < 3 {
			return error('malformed git cat-file --batch header for ${rel}: ${header}')
		}
		sz := parts[2].int()
		if sz < 0 || pos + sz > raw.len {
			return error('truncated git cat-file --batch body for ${rel}: size=${sz}')
		}
		result[rel] = raw[pos..pos + sz]
		pos += sz
		if pos < raw.len && raw[pos] == `\n` {
			pos++
		}
	}
	return result
}

// run_visibility_downgrade_check checks all git-modified V files under src/ against HEAD.
pub fn run_visibility_downgrade_check(repo_root string, mut reg CheckRegistry) []model.CheckDiagnostic {
	if !reg.is_check_enabled(check_visibility_downgrade) || repo_root.len == 0 {
		return []model.CheckDiagnostic{}
	}
	t0 := time.sys_mono_now()
	mut out := []model.CheckDiagnostic{}
	diff_res := os.exec(['git', '-C', repo_root, 'diff', '--name-only', 'HEAD', '--', 'src/'])
	if diff_res.exit_code == 0 {
		mut target_rels := []string{}
		for raw in diff_res.output.split_into_lines() {
			rel := raw.trim_space()
			if !rel.ends_with('.v') || rel.ends_with('_test.v') {
				continue
			}
			if reg.is_path_excluded(rel) {
				continue
			}
			abs := os.join_path(repo_root, rel)
			if !os.exists(abs) {
				continue
			}
			target_rels << rel
		}
		blobs := read_git_head_blobs_batch(repo_root, target_rels) or {
			out << model.CheckDiagnostic{
				check_id: check_visibility_downgrade
				severity: 'error'
				category: 'flow'
				file:     'src/'
				line:     1
				fn_id:    'git_cat_file_batch'
				message:  'fail-closed: ${err}'
			}
			reg.add_timing(check_visibility_downgrade, (time.sys_mono_now() - t0) / 1000)
			return out
		}
		for rel in target_rels {
			head_src := blobs[rel] or { continue }
			abs := os.join_path(repo_root, rel)
			work_src := os.read_file(abs) or { continue }
			out << compare_visibility_downgrades(head_src, work_src, rel)
		}
	} else {
		out << model.CheckDiagnostic{
			check_id: check_visibility_downgrade
			severity: 'error'
			category: 'flow'
			file:     'src/'
			line:     1
			fn_id:    'git_diff'
			message:  'fail-closed: git diff --name-only HEAD -- src/ failed (rc=${diff_res.exit_code})'
		}
	}
	reg.add_timing(check_visibility_downgrade, (time.sys_mono_now() - t0) / 1000)
	return out
}

// format_critical_alert_banner emits an unmistakable [CRITICAL/SEVERE] alert banner
// for any orphan-private-fn or visibility-downgrade diagnostic.
pub fn format_critical_alert_banner(diags []model.CheckDiagnostic) []string {
	mut crit := []model.CheckDiagnostic{}
	for d in diags {
		if d.check_id == check_orphan_private_fn || d.check_id == check_visibility_downgrade {
			crit << d
		}
	}
	if crit.len == 0 {
		return []string{}
	}
	mut lines := [
		'!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!',
		'[CRITICAL/SEVERE] BLOCKING INTEGRITY VIOLATIONS DETECTED (${crit.len})',
		'Non-public unwired/dead code or pub->private visibility downgrade found.',
		'AUDIT ALL CODE CHANGED AROUND THIS SYMBOL:',
	]
	for d in crit {
		lines << '  [CRITICAL/SEVERE:${d.check_id}] ${d.file}:${d.line}:${d.fn_id} — ${d.message} | AUDIT ALL CODE CHANGED AROUND THIS SYMBOL'
	}
	lines << '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!'
	return lines
}
