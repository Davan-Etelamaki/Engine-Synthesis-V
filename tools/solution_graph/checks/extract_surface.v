// Structural token/DOM/CSS extractors for deep cross-surface graph audits:
// agent tool schemas, dispatcher arms, built-in skill tool/action references,
// HTML ID declarations (duplicate detection), CSS rule blocks/stacking context,
// and DiffusionArch enum variants.
module checks

import os

pub struct SkillToolRef {
pub mut:
	skill_id string
	tool     string
	file     string
	line     int
}

pub struct SkillActionRef {
pub mut:
	skill_id string
	tool     string
	action   string
	file     string
	line     int
}

pub struct HtmlDomDecl {
pub mut:
	id   string
	tag  string
	file string
	line int
}

pub struct HtmlDomDup {
pub mut:
	id         string
	first_line int
	dup_line   int
	file       string
}

pub struct CssRuleBlock {
pub mut:
	selectors         []string
	media_context     string
	max_width_raw     string
	max_width_px      f64
	has_max_width     bool
	max_width_none    bool
	z_index           int
	has_z_index       bool
	position          string
	creates_stack_ctx bool
	file              string
	line              int
}

pub struct AgentSchemaSurface {
pub mut:
	tool_names             []string
	control_studio_actions []string
	has_web_search_tail    bool
	has_web_fetch_tail     bool
	schema_file            string
}

// extract_agent_tool_schema_surface tokenizes V string literals inside
// image_agent_tool_schemas_json_ex to extract declared OpenAI tool names and
// the control_studio action enum list.
pub fn extract_agent_tool_schema_surface(content string, rel_path string) AgentSchemaSurface {
	mut out := AgentSchemaSurface{
		schema_file: rel_path
	}
	body := extract_v_fn_body(content, 'image_agent_tool_schemas_json_ex')
	if body.len == 0 {
		return out
	}
	if body.contains('canonical_web_tool_schema_entries') {
		out.has_web_search_tail = true
		out.has_web_fetch_tail = true
	}
	mut seen_tools := map[string]bool{}
	mut seen_actions := map[string]bool{}
	// Parse `"function":{"name":"<tool>"}` inside the schema JSON builder.
	mut pos := 0
	needle := '"function":{"name":"'
	for {
		hit := body.index_after(needle, pos) or { break }
		start := hit + needle.len
		end := body.index_after('"', start) or { break }
		tname := body[start..end].trim_space()
		if tname.len > 0 && !tname.contains('\${') && tname !in seen_tools {
			seen_tools[tname] = true
			out.tool_names << tname
		}
		pos = end + 1
	}
	// Parse control_studio action enum array.
	if cs_pos := body.index('"name":"control_studio"') {
		tail := body[cs_pos..]
		enum_needle := '"action":{"type":"string","enum":['
		if ep := tail.index(enum_needle) {
			arr_start := ep + enum_needle.len
			if arr_end := tail.index_after(']', arr_start) {
				raw_arr := tail[arr_start..arr_end]
				for tok in parse_json_string_array_tokens(raw_arr) {
					if tok.len > 0 && tok !in seen_actions {
						seen_actions[tok] = true
						out.control_studio_actions << tok
					}
				}
			}
		}
	}
	return out
}

// extract_web_tool_names parses tool names emitted by canonical_web_tool_schema_entries
// (both raw OpenAI JSON literals and build_tool_def('<name>', ...) calls).
pub fn extract_web_tool_names(content string) []string {
	body := extract_v_fn_body(content, 'canonical_web_tool_schema_entries')
	if body.len == 0 {
		return []string{}
	}
	mut out := []string{}
	mut seen := map[string]bool{}
	mut pos := 0
	needle := '"function":{"name":"'
	for {
		hit := body.index_after(needle, pos) or { break }
		start := hit + needle.len
		end := body.index_after('"', start) or { break }
		tname := body[start..end].trim_space()
		if tname.len > 0 && !tname.contains('\${') && tname !in seen {
			seen[tname] = true
			out << tname
		}
		pos = end + 1
	}
	mut bpos := 0
	bneedle := 'build_tool_def('
	for {
		hit := body.index_after(bneedle, bpos) or { break }
		after := body[hit + bneedle.len..].trim_space()
		if after.len > 1 && (after[0] == `'` || after[0] == `"`) {
			q := after[0]
			if end := after.index_after(q.ascii_str(), 1) {
				tname := after[1..end].trim_space()
				if tname.len > 0 && is_ident_like_tool(tname) && tname !in seen {
					seen[tname] = true
					out << tname
				}
			}
		}
		bpos = hit + bneedle.len
	}
	return out
}

// extract_agent_dispatched_tools parses the `match tool_name { ... }` switch arms
// inside image_agent_tools*.v using brace-depth tracking (supports multi-value arms).
pub fn extract_agent_dispatched_tools(sources map[string]string) map[string]string {
	mut dispatched := map[string]string{} // tool_name -> "file:line"
	mut files := sources.keys()
	files.sort()
	for rel in files {
		if rel.ends_with('_test.v') {
			continue
		}
		content := sources[rel]
		mut search_pos := 0
		for {
			hit := content.index_after('match tool_name {', search_pos) or { break }
			open_brace := hit + 'match tool_name {'.len - 1
			close_brace := find_matching_brace(content, open_brace)
			if close_brace <= open_brace {
				break
			}
			block_start_line := count_newlines(content[..open_brace]) + 1
			block := content[open_brace + 1..close_brace]
			mut depth := 0
			mut line_offset := 0
			for raw_line in block.split_into_lines() {
				cur_line := block_start_line + line_offset
				line_offset++
				trimmed := strip_line_comment(raw_line).trim_space()
				if depth == 0 && trimmed.len > 0 && !trimmed.starts_with('else') {
					// Top-level match arm: `'tool_a', 'tool_b' {`
					if brace_idx := trimmed.index('{') {
						arm_head := trimmed[..brace_idx].trim_space()
						for lit in extract_v_quoted_literals(arm_head) {
							if lit.len > 0 && is_ident_like_tool(lit) {
								dispatched[lit] = '${rel}:${cur_line}'
							}
						}
					}
				}
				depth += net_brace_delta_outside_strings(raw_line)
				if depth < 0 {
					depth = 0
				}
			}
			search_pos = close_brace + 1
		}
	}
	return dispatched
}

// extract_skill_tool_refs parses builtin_image_agent_skills() in image_agent_skills.v
// to extract tool call references and control_studio(action="...") references.
pub fn extract_skill_tool_refs(content string, rel_path string) ([]SkillToolRef, []SkillActionRef) {
	mut tool_refs := []SkillToolRef{}
	mut action_refs := []SkillActionRef{}
	body := extract_v_fn_body(content, 'builtin_image_agent_skills')
	if body.len == 0 {
		return tool_refs, action_refs
	}
	fn_start_pos := content.index('fn builtin_image_agent_skills') or { 0 }
	base_line := count_newlines(content[..fn_start_pos]) + 1
	mut cur_skill := ''
	lines := body.split_into_lines()
	for idx, raw_line in lines {
		line_no := base_line + idx
		trimmed := raw_line.trim_space()
		if trimmed.starts_with('id:') {
			lits := extract_v_quoted_literals(trimmed['id:'.len..])
			if lits.len > 0 {
				cur_skill = lits[0]
			}
		}
		if trimmed.starts_with('body:') {
			lits := extract_v_quoted_literals(trimmed['body:'.len..])
			if lits.len == 0 {
				continue
			}
			text := lits[0]
			// 1. Extract tool_name( ... ) calls that look like agent tools.
			mut i := 0
			for i < text.len {
				if is_ident_start(text[i]) {
					start := i
					for i < text.len && is_ident_char(text[i]) {
						i++
					}
					ident := text[start..i]
					if i < text.len && text[i] == `(` && is_agent_tool_ref_candidate(ident) {
						// Skip dotted op names like sel.modify( or fx.blur(.
						if start > 0 && text[start - 1] == `.` {
							continue
						}
						tool_refs << SkillToolRef{
							skill_id: cur_skill
							tool:     ident
							file:     rel_path
							line:     line_no
						}
						// Extract control_studio(action="...") argument if present.
						if ident == 'control_studio' {
							if close_p := text.index_after(')', i + 1) {
								arg_slice := text[i + 1..close_p]
								for act in extract_action_arg_values(arg_slice) {
									action_refs << SkillActionRef{
										skill_id: cur_skill
										tool:     'control_studio'
										action:   act
										file:     rel_path
										line:     line_no
									}
								}
							}
						}
					}
				} else {
					i++
				}
			}
		}
	}
	return tool_refs, action_refs
}

fn is_agent_tool_ref_candidate(ident string) bool {
	if ident.len < 4 {
		return false
	}
	if ident in ['control_studio', 'ask_user', 'list_assets', 'list_skills', 'read_skill', 'save_skill',
		'delete_skill', 'inspect_layer_stack', 'inspect_result', 'analyze_image_region', 'web_search',
		'web_fetch', 'batch'] {
		return true
	}
	for pfx in ['run_', 'list_', 'inspect_', 'analyze_', 'control_', 'ask_', 'read_', 'save_',
		'delete_', 'exec_', 'get_', 'set_', 'apply_'] {
		if ident.starts_with(pfx) {
			return true
		}
	}
	return false
}

fn extract_action_arg_values(arg_slice string) []string {
	mut out := []string{}
	mut pos := 0
	for {
		hit := arg_slice.index_after('action=', pos) or { break }
		mut i := hit + 'action='.len
		for i < arg_slice.len && arg_slice[i].is_space() {
			i++
		}
		// Handle escaped quotes inside V string literal (`\"clear_mask\"`) or plain quotes.
		mut raw := ''
		if i + 1 < arg_slice.len && arg_slice[i] == `\\` && (arg_slice[i + 1] == `"`
			|| arg_slice[i + 1] == `'`) {
			q := arg_slice[i + 1]
			start := i + 2
			mut j := start
			for j < arg_slice.len {
				if arg_slice[j] == `\\` && j + 1 < arg_slice.len && arg_slice[j + 1] == q {
					break
				}
				j++
			}
			raw = arg_slice[start..j]
			pos = j + 2
		} else if i < arg_slice.len && (arg_slice[i] == `"` || arg_slice[i] == `'`) {
			q := arg_slice[i]
			start := i + 1
			end := arg_slice.index_after(q.ascii_str(), start) or { break }
			raw = arg_slice[start..end]
			pos = end + 1
		} else {
			pos = i + 1
			continue
		}
		// Support union docs like `"undo"|"redo"`.
		clean := raw.trim_space()
		if clean.len > 0 && clean != '...' {
			out << clean
		}
	}
	return out
}

// extract_html_dom_ids_with_dups parses HTML element tags (skipping <script>, <style>,
// and <!-- comments -->) to return unique ID declarations and duplicate ID pairs.
pub fn extract_html_dom_ids_with_dups(content string, rel_path string) ([]HtmlDomDecl, []HtmlDomDup) {
	mut decls := []HtmlDomDecl{}
	mut dups := []HtmlDomDup{}
	mut first_seen := map[string]int{}
	mut i := 0
	mut line := 1
	n := content.len
	for i < n {
		c := content[i]
		if c == `\n` {
			line++
			i++
			continue
		}
		if c == `<` {
			// Skip HTML comments <!-- ... -->
			if content[i..].starts_with('<!--') {
				end := content.index_after('-->', i + 4) or { break }
				line += count_newlines(content[i..end + 3])
				i = end + 3
				continue
			}
			// Closing tag
			if i + 1 < n && content[i + 1] == `/` {
				gt := content.index_after('>', i + 2) or { break }
				line += count_newlines(content[i..gt + 1])
				i = gt + 1
				continue
			}
			// Doctype / processing instruction
			if i + 1 < n && (content[i + 1] == `!` || content[i + 1] == `?`) {
				gt := content.index_after('>', i + 2) or { break }
				line += count_newlines(content[i..gt + 1])
				i = gt + 1
				continue
			}
			// Opening tag: read tag name
			mut j := i + 1
			for j < n && is_html_tag_char(content[j]) {
				j++
			}
			tag := content[i + 1..j].to_lower()
			tag_line := line
			if tag.len == 0 {
				i++
				continue
			}
			// Scan attributes until unquoted `>`.
			mut in_q := u8(0)
			mut attr_start := j
			for j < n {
				ch := content[j]
				if ch == `\n` {
					line++
				}
				if in_q != 0 {
					if ch == in_q {
						in_q = 0
					}
					j++
					continue
				}
				if ch == `"` || ch == `'` {
					in_q = ch
					j++
					continue
				}
				if ch == `>` {
					break
				}
				j++
			}
			attr_slice := content[attr_start..j]
			if dom_id := extract_html_attr_id(attr_slice) {
				if dom_id.len > 0 {
					if prev_line := first_seen[dom_id] {
						dups << HtmlDomDup{
							id:         dom_id
							first_line: prev_line
							dup_line:   tag_line
							file:       rel_path
						}
					} else {
						first_seen[dom_id] = tag_line
						decls << HtmlDomDecl{
							id:   dom_id
							tag:  tag
							file: rel_path
							line: tag_line
						}
					}
				}
			}
			i = if j < n { j + 1 } else { n }
			// Skip raw text content inside <script> and <style>.
			if tag == 'script' || tag == 'style' {
				close_tag := '</${tag}>'
				low_tail := content[i..].to_lower()
				if end_rel := low_tail.index(close_tag) {
					line += count_newlines(content[i..i + end_rel + close_tag.len])
					i = i + end_rel + close_tag.len
				} else {
					break
				}
			}
			continue
		}
		i++
	}
	return decls, dups
}

fn extract_html_attr_id(attrs string) ?string {
	mut i := 0
	n := attrs.len
	for i < n {
		for i < n && attrs[i].is_space() {
			i++
		}
		if i >= n {
			break
		}
		name_start := i
		for i < n && !attrs[i].is_space() && attrs[i] != `=` && attrs[i] != `/` {
			i++
		}
		if i == name_start {
			i++
			continue
		}
		attr_name := attrs[name_start..i].to_lower()
		for i < n && attrs[i].is_space() {
			i++
		}
		if i >= n || attrs[i] != `=` {
			continue
		}
		i++
		for i < n && attrs[i].is_space() {
			i++
		}
		if i >= n {
			break
		}
		mut val := ''
		if attrs[i] == `"` || attrs[i] == `'` {
			q := attrs[i]
			i++
			vs := i
			for i < n && attrs[i] != q {
				i++
			}
			val = attrs[vs..i]
			if i < n {
				i++
			}
		} else {
			vs := i
			for i < n && !attrs[i].is_space() {
				i++
			}
			val = attrs[vs..i]
		}
		if attr_name == 'id' {
			return val
		}
	}
	return none
}

// extract_css_rules parses all <style>...</style> blocks in an HTML file into structured
// CssRuleBlock nodes, stripping comments, resolving CSS custom properties (--var),
// and tracking enclosing @media contexts.
pub fn extract_css_rules(html_content string, rel_path string) []CssRuleBlock {
	mut css_vars := map[string]string{}
	mut blocks := []string{}
	mut base_lines := []int{}
	mut pos := 0
	low := html_content.to_lower()
	for {
		st_hit := low.index_after('<style', pos) or { break }
		gt := low.index_after('>', st_hit + 6) or { break }
		body_start := gt + 1
		end_hit := low.index_after('</style>', body_start) or { break }
		base_line := count_newlines(html_content[..body_start]) + 1
		css_raw := html_content[body_start..end_hit]
		blocks << css_raw
		base_lines << base_line
		cleaned := strip_css_comments(css_raw)
		for decl in cleaned.split(';') {
			d := decl.trim_space()
			if d.contains('--') {
				after_dash := if idx := d.index('--') { d[idx..] } else { '' }
				if colon := after_dash.index(':') {
					vname := after_dash[..colon].trim_space().to_lower()
					vval := after_dash[colon + 1..].trim_space().replace('!important', '').trim_space().to_lower()
					if vname.starts_with('--') && vval.len > 0 && vname !in css_vars {
						css_vars[vname] = vval
					}
				}
			}
		}
		pos = end_hit + 8
	}
	mut rules := []CssRuleBlock{}
	for idx, css_raw in blocks {
		rules << parse_css_stylesheet(css_raw, rel_path, base_lines[idx], '', css_vars)
	}
	return rules
}

fn resolve_css_var_value(raw string, css_vars map[string]string) string {
	mut cur := raw.trim_space().to_lower()
	for depth := 0; depth < 6; depth++ {
		if !cur.starts_with('var(') || !cur.ends_with(')') {
			return cur
		}
		inner := cur[4..cur.len - 1].trim_space()
		vname := inner.all_before(',').trim_space()
		fallback := if inner.contains(',') { inner.all_after(',').trim_space() } else { '' }
		if resolved := css_vars[vname] {
			cur = resolved
		} else if fallback.len > 0 {
			cur = fallback
		} else {
			return cur
		}
	}
	return cur
}

fn parse_css_stylesheet(css string, rel_path string, base_line int, media_ctx string, css_vars map[string]string) []CssRuleBlock {
	mut rules := []CssRuleBlock{}
	mut i := 0
	mut line := base_line
	n := css.len
	for i < n {
		// Skip whitespace and /* ... */ comments.
		for i < n {
			if css[i].is_space() {
				if css[i] == `\n` {
					line++
				}
				i++
			} else if i + 1 < n && css[i] == `/` && css[i + 1] == `*` {
				end := css.index_after('*/', i + 2) or {
					i = n
					break
				}
				line += count_newlines(css[i..end + 2])
				i = end + 2
			} else {
				break
			}
		}
		if i >= n {
			break
		}
		header_start := i
		header_line := line
		for i < n && css[i] != `{` && css[i] != `;` {
			if css[i] == `\n` {
				line++
			}
			i++
		}
		if i >= n {
			break
		}
		if css[i] == `;` {
			i++
			continue
		}
		header := strip_css_comments(css[header_start..i]).trim_space()
		open_b := i
		close_b := find_matching_brace_css(css, open_b)
		if close_b <= open_b {
			break
		}
		body := css[open_b + 1..close_b]
		body_line := line
		line += count_newlines(css[open_b..close_b + 1])
		i = close_b + 1

		if header.starts_with('@media') || header.starts_with('@supports')
			|| header.starts_with('@layer') {
			rules << parse_css_stylesheet(body, rel_path, body_line, header, css_vars)
			continue
		}
		if header.starts_with('@') {
			continue
		}
		mut selectors := []string{}
		for s in header.split(',') {
			ts := s.trim_space()
			if ts.len > 0 {
				selectors << ts
			}
		}
		if selectors.len == 0 {
			continue
		}
		mut rule := CssRuleBlock{
			selectors:     selectors
			media_context: media_ctx
			file:          rel_path
			line:          header_line
		}
		decls := strip_css_comments(body).split(';')
		for d in decls {
			colon := d.index(':') or { continue }
			prop := d[..colon].trim_space().to_lower()
			val := d[colon + 1..].trim_space()
			clean_val := resolve_css_var_value(val.replace('!important', '').trim_space().to_lower(), css_vars)
			match prop {
				'max-width' {
					rule.has_max_width = true
					rule.max_width_raw = clean_val
					if clean_val == 'none' {
						rule.max_width_none = true
					} else if px := parse_css_px(clean_val) {
						rule.max_width_px = px
					}
				}
				'z-index' {
					if zi := parse_css_int(clean_val) {
						rule.has_z_index = true
						rule.z_index = zi
					}
				}
				'position' {
					rule.position = clean_val
				}
				'isolation' {
					if clean_val == 'isolate' {
						rule.creates_stack_ctx = true
					}
				}
				'transform', 'filter', 'contain', 'backdrop-filter' {
					if clean_val != 'none' && clean_val.len > 0 {
						rule.creates_stack_ctx = true
					}
				}
				'opacity' {
					op := clean_val.f64()
					if clean_val.len > 0 && op < 1.0 {
						rule.creates_stack_ctx = true
					}
				}
				else {}
			}
		}
		rules << rule
	}
	return rules
}

// extract_diffusion_arch_variants parses `pub enum DiffusionArch { ... }` excluding `unknown`.
pub fn extract_diffusion_arch_variants(content string) []string {
	mut out := []string{}
	idx := content.index('enum DiffusionArch {') or { return out }
	open_b := idx + 'enum DiffusionArch {'.len - 1
	close_b := find_matching_brace(content, open_b)
	if close_b <= open_b {
		return out
	}
	block := content[open_b + 1..close_b]
	for raw_line in block.split_into_lines() {
		cleaned := strip_line_comment(raw_line).trim_space()
		if cleaned.len == 0 {
			continue
		}
		name := cleaned.all_before('=').trim_space()
		if name.len > 0 && name != 'unknown' && is_ident_like_tool(name) {
			out << name
		}
	}
	return out
}

// extract_js_get_element_by_id_refs parses literal getElementById('...') / ("...") calls in JS.
pub fn extract_js_get_element_by_id_refs(content string, rel_path string) []HtmlDomDecl {
	mut out := []HtmlDomDecl{}
	lines := content.split_into_lines()
	for idx, raw_line in lines {
		line_no := idx + 1
		for marker in ["getElementById('", 'getElementById("'] {
			q := marker[marker.len - 1].ascii_str()
			mut pos := 0
			for {
				hit := raw_line.index_after(marker, pos) or { break }
				start := hit + marker.len
				end := raw_line.index_after(q, start) or { break }
				dom_id := raw_line[start..end].trim_space()
				if dom_id.len > 0 && !dom_id.contains('\${') {
					out << HtmlDomDecl{
						id:   dom_id
						tag:  'ref'
						file: rel_path
						line: line_no
					}
				}
				pos = end + 1
			}
		}
	}
	return out
}

// --- Shared lightweight lexing/structural helpers ---

fn extract_v_fn_body(content string, fn_name string) string {
	marker := 'fn ${fn_name}('
	start := content.index(marker) or { return '' }
	open_b := content.index_after('{', start + marker.len) or { return '' }
	close_b := find_matching_brace(content, open_b)
	if close_b <= open_b {
		return ''
	}
	return content[open_b + 1..close_b]
}

fn find_matching_brace(s string, open_pos int) int {
	if open_pos < 0 || open_pos >= s.len || s[open_pos] != `{` {
		return -1
	}
	mut depth := 0
	mut i := open_pos
	mut in_str := u8(0)
	for i < s.len {
		c := s[i]
		if in_str != 0 {
			if c == `\\` {
				i += 2
				continue
			}
			if c == in_str {
				in_str = 0
			}
			i++
			continue
		}
		if c == `/` && i + 1 < s.len && s[i + 1] == `/` {
			for i < s.len && s[i] != `\n` {
				i++
			}
			continue
		}
		if c == `'` || c == `"` {
			in_str = c
			i++
			continue
		}
		if c == `{` {
			depth++
		} else if c == `}` {
			depth--
			if depth == 0 {
				return i
			}
		}
		i++
	}
	return -1
}

fn find_matching_brace_css(s string, open_pos int) int {
	if open_pos < 0 || open_pos >= s.len || s[open_pos] != `{` {
		return -1
	}
	mut depth := 0
	mut i := open_pos
	for i < s.len {
		if i + 1 < s.len && s[i] == `/` && s[i + 1] == `*` {
			end := s.index_after('*/', i + 2) or { return -1 }
			i = end + 2
			continue
		}
		if s[i] == `{` {
			depth++
		} else if s[i] == `}` {
			depth--
			if depth == 0 {
				return i
			}
		}
		i++
	}
	return -1
}

fn strip_css_comments(s string) string {
	mut out := []u8{cap: s.len}
	mut i := 0
	for i < s.len {
		if i + 1 < s.len && s[i] == `/` && s[i + 1] == `*` {
			end := s.index_after('*/', i + 2) or { break }
			i = end + 2
			continue
		}
		out << s[i]
		i++
	}
	return out.bytestr()
}

fn strip_line_comment(s string) string {
	mut in_str := u8(0)
	for i := 0; i < s.len; i++ {
		c := s[i]
		if in_str != 0 {
			if c == `\\` {
				i++
				continue
			}
			if c == in_str {
				in_str = 0
			}
			continue
		}
		if c == `'` || c == `"` {
			in_str = c
			continue
		}
		if c == `/` && i + 1 < s.len && s[i + 1] == `/` {
			return s[..i]
		}
	}
	return s
}

fn net_brace_delta_outside_strings(line string) int {
	clean := strip_line_comment(line)
	mut delta := 0
	mut in_str := u8(0)
	for i := 0; i < clean.len; i++ {
		c := clean[i]
		if in_str != 0 {
			if c == `\\` {
				i++
				continue
			}
			if c == in_str {
				in_str = 0
			}
			continue
		}
		if c == `'` || c == `"` {
			in_str = c
			continue
		}
		if c == `{` {
			delta++
		} else if c == `}` {
			delta--
		}
	}
	return delta
}

fn extract_v_quoted_literals(s string) []string {
	mut out := []string{}
	mut i := 0
	for i < s.len {
		if s[i] == `'` || s[i] == `"` {
			q := s[i]
			i++
			start := i
			for i < s.len {
				if s[i] == `\\` && i + 1 < s.len {
					i += 2
					continue
				}
				if s[i] == q {
					break
				}
				i++
			}
			out << s[start..i]
			if i < s.len {
				i++
			}
		} else {
			i++
		}
	}
	return out
}

fn parse_json_string_array_tokens(raw string) []string {
	return extract_v_quoted_literals(raw)
}

fn parse_css_px(val string) ?f64 {
	if !val.ends_with('px') {
		return none
	}
	num := val[..val.len - 2].trim_space()
	if num.len == 0 {
		return none
	}
	return num.f64()
}

fn parse_css_int(val string) ?int {
	if val.len == 0 {
		return none
	}
	mut i := 0
	if val[0] == `-` || val[0] == `+` {
		i = 1
	}
	if i >= val.len {
		return none
	}
	for i < val.len {
		if !val[i].is_digit() {
			return none
		}
		i++
	}
	return val.int()
}

fn is_ident_start(c u8) bool {
	return c.is_letter() || c == `_`
}

pub fn is_ident_char(c u8) bool {
	return c.is_letter() || c.is_digit() || c == `_`
}

fn is_html_tag_char(c u8) bool {
	return c.is_letter() || c.is_digit() || c == `-` || c == `_`
}

fn is_ident_like_tool(s string) bool {
	if s.len == 0 || !is_ident_start(s[0]) {
		return false
	}
	for i := 1; i < s.len; i++ {
		if !is_ident_char(s[i]) {
			return false
		}
	}
	return true
}

fn count_newlines(s string) int {
	mut c := 0
	for b in s.bytes() {
		if b == `\n` {
			c++
		}
	}
	return c
}

fn read_repo_file(repo_root string, rel_path string) string {
	abs := os.join_path(repo_root, rel_path)
	return os.read_file(abs) or { '' }
}
