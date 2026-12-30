module web_tools

import strings

// Iterative zero-recursion HTML-to-Markdown synthesizer.
// Implements:
//   - Flat arena DOM parser with bounded depth (no call-stack recursion)
//   - Content-revision watermark fallback (aria-label / title / svg <title>)
//   - Serialized-state hidden JSON pruning (<script id="__NEXT_DATA__">, hidden JSON >= 512B)
//   - Dynamic CommonMark fenced code blocks (longest inner run + 1, tilde fallback)
//   - Safe GFM tables (cell pipe/newline escaping, column normalization, saturating span guard)
//   - Two-pass referenced-only anchor preservation

const md_max_dom_depth = 2048
const md_max_dom_nodes = 131_072
const md_hidden_json_min_bytes = 512
const md_max_table_cols = 64
const md_max_conversion_ops = 262_144
const md_max_text_scan_ops = 262_144
const md_max_text_scan_bytes = 4 * 1024 * 1024
const md_max_output_bytes = 1 * 1024 * 1024

struct MdCostMeter {
mut:
	max_conv_ops   int = md_max_conversion_ops
	max_scan_ops   int = md_max_text_scan_ops
	max_scan_bytes int = md_max_text_scan_bytes
	max_out_bytes  int = md_max_output_bytes
	conv_ops       int
	scan_ops       int
	scan_bytes     int
	out_bytes      int
	exhausted      bool
}

fn (mut m MdCostMeter) charge_conv(ops int) bool {
	if m.exhausted {
		return false
	}
	if ops < 0 {
		m.exhausted = true
		return false
	}
	if ops > 0 && (m.conv_ops > m.max_conv_ops - ops) {
		m.conv_ops = m.max_conv_ops
		m.exhausted = true
		return false
	}
	m.conv_ops += ops
	return true
}

fn (mut m MdCostMeter) charge_scan(ops int, bytes int) bool {
	if m.exhausted {
		return false
	}
	if ops < 0 || bytes < 0 {
		m.exhausted = true
		return false
	}
	if ops > 0 && (m.scan_ops > m.max_scan_ops - ops) {
		m.scan_ops = m.max_scan_ops
		m.exhausted = true
		return false
	}
	if bytes > 0 && (m.scan_bytes > m.max_scan_bytes - bytes) {
		m.scan_bytes = m.max_scan_bytes
		m.exhausted = true
		return false
	}
	m.scan_ops += ops
	m.scan_bytes += bytes
	return true
}

fn (mut m MdCostMeter) charge_out(bytes int) bool {
	if m.exhausted {
		return false
	}
	if bytes < 0 {
		m.exhausted = true
		return false
	}
	if bytes > 0 && (m.out_bytes > m.max_out_bytes - bytes) {
		m.out_bytes = m.max_out_bytes
		m.exhausted = true
		return false
	}
	m.out_bytes += bytes
	return true
}

enum HtmlNodeKind {
	document
	element
	text
}

struct HtmlNode {
mut:
	kind         HtmlNodeKind
	tag          string
	attrs        map[string]string
	text         string
	parent       int = -1
	first_child  int = -1
	last_child   int = -1
	next_sibling int = -1
}

struct HtmlArena {
mut:
	nodes []HtmlNode
}

fn (mut a HtmlArena) add_node(node &HtmlNode) int {
	if a.nodes.len >= md_max_dom_nodes {
		return -1
	}
	idx := a.nodes.len
	a.nodes << *node
	return idx
}

fn (mut a HtmlArena) append_child(parent_idx int, child_idx int) {
	if parent_idx < 0 || child_idx < 0 || parent_idx >= a.nodes.len || child_idx >= a.nodes.len {
		return
	}
	a.nodes[child_idx].parent = parent_idx
	if a.nodes[parent_idx].first_child == -1 {
		a.nodes[parent_idx].first_child = child_idx
		a.nodes[parent_idx].last_child = child_idx
	} else {
		prev := a.nodes[parent_idx].last_child
		a.nodes[prev].next_sibling = child_idx
		a.nodes[parent_idx].last_child = child_idx
	}
}

fn is_void_html_tag(tag string) bool {
	return tag in ['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta',
		'param', 'source', 'track', 'wbr']
}

fn is_raw_text_html_tag(tag string) bool {
	return tag == 'script' || tag == 'style' || tag == 'noscript'
}

fn is_ascii_space(b u8) bool {
	return b == ` ` || b == `\t` || b == `\n` || b == `\r` || b == `\f` || b == `\v`
}

fn is_tag_name_char(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `-`
		|| b == `_` || b == `:`
}

fn parse_html_attrs(raw string) (map[string]string, bool) {
	mut attrs := map[string]string{}
	mut i := 0
	mut self_closing := false
	n := raw.len
	for i < n {
		for i < n && is_ascii_space(raw[i]) {
			i++
		}
		if i >= n {
			break
		}
		if raw[i] == `/` {
			self_closing = true
			i++
			continue
		}
		name_start := i
		for i < n && !is_ascii_space(raw[i]) && raw[i] != `=` && raw[i] != `/` && raw[i] != `>` {
			i++
		}
		if i == name_start {
			i++
			continue
		}
		name := raw[name_start..i].to_lower()
		for i < n && is_ascii_space(raw[i]) {
			i++
		}
		mut val := ''
		if i < n && raw[i] == `=` {
			i++
			for i < n && is_ascii_space(raw[i]) {
				i++
			}
			if i < n && (raw[i] == `"` || raw[i] == `'`) {
				q := raw[i]
				i++
				val_start := i
				for i < n && raw[i] != q {
					i++
				}
				val = decode_html_entities(raw[val_start..i])
				if i < n {
					i++
				}
			} else {
				val_start := i
				for i < n && !is_ascii_space(raw[i]) && raw[i] != `>` {
					if raw[i] == `/` && i + 1 == n {
						break
					}
					i++
				}
				val = decode_html_entities(raw[val_start..i])
			}
		}
		attrs[name] = val
	}
	return attrs, self_closing
}

// find_tag_close finds the closing '>' of an HTML tag, respecting quoted attribute values.
fn find_tag_close(s string, start int) int {
	mut i := start
	mut quote := u8(0)
	for i < s.len {
		c := s[i]
		if quote != 0 {
			if c == quote {
				quote = 0
			}
		} else if c == `"` || c == `'` {
			quote = c
		} else if c == `>` {
			return i
		}
		i++
	}
	return -1
}

fn find_ascii_ci_after(s string, lower_pat string, start int) ?int {
	if lower_pat.len == 0 || start < 0 || start + lower_pat.len > s.len {
		return none
	}
	limit := s.len - lower_pat.len
	for i := start; i <= limit; i++ {
		mut matched := true
		for j := 0; j < lower_pat.len; j++ {
			mut c := s[i + j]
			if c >= `A` && c <= `Z` {
				c += 32
			}
			if c != lower_pat[j] {
				matched = false
				break
			}
		}
		if matched {
			return i
		}
	}
	return none
}

fn parse_html_to_arena(raw string, mut meter MdCostMeter) HtmlArena {
	mut arena := HtmlArena{
		nodes: []HtmlNode{cap: 128}
	}
	root := arena.add_node(&HtmlNode{
		kind: .document
		tag:  '#document'
	})
	mut stack := [root]
	mut i := 0
	n := raw.len
	for i < n {
		if !meter.charge_scan(1, 0) {
			break
		}
		lt := raw.index_after('<', i) or {
			if i < n {
				txt := raw[i..]
				if txt.len > 0 && meter.charge_scan(0, txt.len) {
					tid := arena.add_node(&HtmlNode{
						kind: .text
						text: txt
					})
					if tid >= 0 {
						arena.append_child(stack[stack.len - 1], tid)
					}
				}
			}
			break
		}
		if lt > i {
			txt := raw[i..lt]
			if !meter.charge_scan(0, txt.len) {
				break
			}
			tid := arena.add_node(&HtmlNode{
				kind: .text
				text: txt
			})
			if tid >= 0 {
				arena.append_child(stack[stack.len - 1], tid)
			}
		}
		// Comment <!-- ... -->
		if lt + 4 <= n && raw[lt..lt + 4] == '<!--' {
			end_c := raw.index_after('-->', lt + 4) or {
				i = n
				break
			}
			i = end_c + 3
			continue
		}
		// Doctype or processing instruction <!...> / <?...>
		if lt + 1 < n && (raw[lt + 1] == `!` || raw[lt + 1] == `?`) {
			gt := find_tag_close(raw, lt + 2)
			if gt < 0 {
				break
			}
			i = gt + 1
			continue
		}
		// Closing tag </tag>
		if lt + 1 < n && raw[lt + 1] == `/` {
			gt := raw.index_after('>', lt + 2) or {
				i = n
				break
			}
			close_tag := raw[lt + 2..gt].trim_space().to_lower()
			// Pop up to matching tag on stack (keep root at index 0)
			for k := stack.len - 1; k >= 1; k-- {
				if arena.nodes[stack[k]].tag == close_tag {
					for stack.len > k {
						stack.delete_last()
					}
					break
				}
			}
			i = gt + 1
			continue
		}
		// Opening tag <tag ...>
		mut t_pos := lt + 1
		if t_pos >= n || !is_tag_name_char(raw[t_pos]) {
			// Literal '<'
			tid := arena.add_node(&HtmlNode{
				kind: .text
				text: '<'
			})
			if tid >= 0 {
				arena.append_child(stack[stack.len - 1], tid)
			}
			i = lt + 1
			continue
		}
		for t_pos < n && is_tag_name_char(raw[t_pos]) {
			t_pos++
		}
		tag_name := raw[lt + 1..t_pos].to_lower()
		gt := find_tag_close(raw, t_pos)
		if gt < 0 {
			break
		}
		attr_slice := if gt > t_pos { raw[t_pos..gt] } else { '' }
		attrs, self_closing := parse_html_attrs(attr_slice)
		elem_id := arena.add_node(&HtmlNode{
			kind:  .element
			tag:   tag_name
			attrs: attrs
		})
		if elem_id >= 0 {
			arena.append_child(stack[stack.len - 1], elem_id)
		}
		i = gt + 1
		// Raw-text elements: skip directly to matching closing tag (zero whole-tail lowercase alloc).
		if is_raw_text_html_tag(tag_name) && !self_closing {
			close_pat := '</${tag_name}'
			if close_pos := find_ascii_ci_after(raw, close_pat, i) {
				close_gt := raw.index_after('>', close_pos + close_pat.len) or { n - 1 }
				i = close_gt + 1
			} else {
				i = n
			}
			continue
		}
		if !self_closing && !is_void_html_tag(tag_name) && elem_id >= 0
			&& stack.len < md_max_dom_depth {
			stack << elem_id
		}
	}
	return arena
}

// inline_style_display_none parses inline CSS declarations honoring !important precedence.
fn inline_style_display_none(style string) bool {
	if style.len == 0 {
		return false
	}
	mut has_important := false
	mut important_val := ''
	mut normal_val := ''
	for decl in style.split(';') {
		colon := decl.index(':') or { continue }
		prop := decl[..colon].trim_space().to_lower()
		if prop != 'display' {
			continue
		}
		mut val := decl[colon + 1..].trim_space().to_lower()
		mut is_imp := false
		if imp_idx := val.index('!important') {
			is_imp = true
			val = val[..imp_idx].trim_space()
		}
		if is_imp {
			has_important = true
			important_val = val
		} else if !has_important {
			normal_val = val
		}
	}
	effective := if has_important { important_val } else { normal_val }
	return effective == 'none'
}

// is_nonrendered_serialized_state drops hidden single-text-child elements whose trimmed
// text is >= 512 bytes and JSON-like ({...} or [...]), pruning framework hydration blobs
// without discarding collapsed <details> or short hidden labels.
fn is_nonrendered_serialized_state(arena &HtmlArena, idx int) bool {
	node := arena.nodes[idx]
	if node.kind != .element {
		return false
	}
	id_val := node.attrs['id'] or { '' }
	if id_val == '__NEXT_DATA__' || id_val == '__NUXT_DATA__' {
		return true
	}
	has_hidden := 'hidden' in node.attrs
	style := node.attrs['style'] or { '' }
	if !has_hidden && !inline_style_display_none(style) {
		return false
	}
	// Must be single text child (or text-only) with trimmed len >= 512 and JSON envelope.
	fc := node.first_child
	if fc < 0 {
		return false
	}
	if arena.nodes[fc].next_sibling != -1 || arena.nodes[fc].kind != .text {
		return false
	}
	trimmed := arena.nodes[fc].text.trim_space()
	if trimmed.len < md_hidden_json_min_bytes {
		return false
	}
	return (trimmed.starts_with('{') && trimmed.ends_with('}'))
		|| (trimmed.starts_with('[') && trimmed.ends_with(']'))
}

fn is_code_control_element(node &HtmlNode) bool {
	if node.tag == 'button' || node.tag == 'input' {
		return true
	}
	role := (node.attrs['role'] or { '' }).trim_space().to_lower()
	return role == 'button'
}

fn is_widget_fallback_element(node &HtmlNode) bool {
	if node.tag in ['a', 'button', 'svg', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6'] {
		return true
	}
	if 'role' in node.attrs || 'aria-label' in node.attrs || 'title' in node.attrs {
		return true
	}
	return false
}

fn extract_svg_title_text(arena &HtmlArena, svg_idx int, mut meter MdCostMeter) string {
	mut child := arena.nodes[svg_idx].first_child
	for child >= 0 {
		if !meter.charge_scan(1, 0) {
			break
		}
		cn := arena.nodes[child]
		if cn.kind == .element && cn.tag == 'title' {
			mut sb := strings.new_builder(64)
			mut tc := cn.first_child
			for tc >= 0 {
				if !meter.charge_scan(1, arena.nodes[tc].text.len) {
					break
				}
				if arena.nodes[tc].kind == .text {
					sb.write_string(decode_html_entities(arena.nodes[tc].text))
				}
				tc = arena.nodes[tc].next_sibling
			}
			res := collapse_whitespace(sb.str())
			if res.len > 0 {
				return res
			}
		}
		child = cn.next_sibling
	}
	return ''
}

fn extract_fallback_label(arena &HtmlArena, idx int, mut meter MdCostMeter) string {
	node := arena.nodes[idx]
	if al := node.attrs['aria-label'] {
		if !meter.charge_scan(1, al.len) {
			return ''
		}
		c := collapse_whitespace(al)
		if c.len > 0 {
			return c
		}
	}
	if ti := node.attrs['title'] {
		if !meter.charge_scan(1, ti.len) {
			return ''
		}
		c := collapse_whitespace(ti)
		if c.len > 0 {
			return c
		}
	}
	if node.tag == 'svg' {
		return extract_svg_title_text(arena, idx, mut meter)
	}
	return ''
}

// collect_referenced_anchors performs Pass 1 iteratively to record all anchor IDs
// referenced by local #fragment links or table headers="..." attributes.
fn collect_referenced_anchors(arena &HtmlArena, mut meter MdCostMeter) map[string]bool {
	mut refs := map[string]bool{}
	for node in arena.nodes {
		if node.kind != .element {
			continue
		}
		if !meter.charge_scan(1, 0) {
			break
		}
		if href := node.attrs['href'] {
			h := href.trim_space()
			if h.starts_with('#') && h.len > 1 {
				refs[h[1..]] = true
			}
		}
		if hdrs := node.attrs['headers'] {
			for tok in hdrs.split(' ') {
				t := tok.trim_space()
				if t.len > 0 {
					refs[t] = true
				}
			}
		}
	}
	return refs
}

// compute_code_fence computes dynamic CommonMark fence sizing:
// fence_len = max(3, longest_consecutive_run(code, marker) + 1).
// Switches marker to '~' when info string contains backticks.
fn compute_code_fence(code string, info string) (string, string) {
	clean_info := collapse_whitespace(info)
	marker := if clean_info.contains('`') { u8(`~`) } else { u8(96) }
	mut longest := 0
	mut cur := 0
	for b in code.bytes() {
		if b == marker {
			cur++
			if cur > longest {
				longest = cur
			}
		} else {
			cur = 0
		}
	}
	fence_len := if longest + 1 > 3 { longest + 1 } else { 3 }
	return strings.repeat(marker, fence_len), clean_info
}

fn collect_code_text_iterative(arena &HtmlArena, root_idx int, mut meter MdCostMeter) string {
	mut sb := strings.new_builder(256)
	mut stack := []int{cap: 32}
	mut child := arena.nodes[root_idx].first_child
	mut rev := []int{}
	for child >= 0 {
		if !meter.charge_scan(1, 0) {
			break
		}
		rev << child
		child = arena.nodes[child].next_sibling
	}
	for k := rev.len - 1; k >= 0; k-- {
		stack << rev[k]
	}
	for stack.len > 0 {
		idx := stack[stack.len - 1]
		stack.delete_last()
		node := arena.nodes[idx]
		if !meter.charge_scan(1, node.text.len) {
			break
		}
		if node.kind == .text {
			sb.write_string(decode_html_entities(node.text))
			continue
		}
		if node.kind == .element {
			if is_code_control_element(&node) || is_raw_text_html_tag(node.tag) {
				continue
			}
			if node.tag == 'br' {
				sb.write_u8(`\n`)
				continue
			}
			mut c := node.first_child
			mut children := []int{}
			for c >= 0 {
				if !meter.charge_scan(1, 0) {
					break
				}
				children << c
				c = arena.nodes[c].next_sibling
			}
			for k := children.len - 1; k >= 0; k-- {
				stack << children[k]
			}
		}
	}
	return sb.str()
}

fn saturating_span_parse(raw string) int {
	s := raw.trim_space()
	if s.len == 0 {
		return 1
	}
	mut val := 0
	for b in s.bytes() {
		if b < `0` || b > `9` {
			break
		}
		if val > 1000 {
			return 1000
		}
		val = val * 10 + int(b - `0`)
	}
	return if val <= 0 { 1 } else { val }
}

fn escape_gfm_cell(raw string) string {
	collapsed := collapse_whitespace(raw)
	if collapsed.len == 0 {
		return ''
	}
	return collapsed.replace('|', '\\|')
}

fn collect_plain_text_iterative(arena &HtmlArena, root_idx int, mut meter MdCostMeter) string {
	mut sb := strings.new_builder(64)
	mut stack := []int{cap: 16}
	mut c := arena.nodes[root_idx].first_child
	mut rev := []int{}
	for c >= 0 {
		if !meter.charge_scan(1, 0) {
			break
		}
		rev << c
		c = arena.nodes[c].next_sibling
	}
	for k := rev.len - 1; k >= 0; k-- {
		stack << rev[k]
	}
	for stack.len > 0 {
		idx := stack[stack.len - 1]
		stack.delete_last()
		node := arena.nodes[idx]
		if !meter.charge_scan(1, node.text.len) {
			break
		}
		if node.kind == .text {
			sb.write_string(decode_html_entities(node.text))
			continue
		}
		if node.kind == .element {
			if is_raw_text_html_tag(node.tag) || is_nonrendered_serialized_state(arena, idx) {
				continue
			}
			if node.tag == 'br' {
				sb.write_u8(` `)
				continue
			}
			mut ch := node.first_child
			mut kids := []int{}
			for ch >= 0 {
				if !meter.charge_scan(1, 0) {
					break
				}
				kids << ch
				ch = arena.nodes[ch].next_sibling
			}
			for k := kids.len - 1; k >= 0; k-- {
				stack << kids[k]
			}
		}
	}
	return collapse_whitespace(sb.str())
}

// render_gfm_table_iterative renders a <table> node into safe GFM Markdown.
// Rejects colspan/rowspan > 1 (falling back to plain rows), escapes pipes and
// newlines, synthesizes an empty header when <thead> is absent, and normalizes
// column counts across rows.
fn render_gfm_table_iterative(arena &HtmlArena, table_idx int, mut meter MdCostMeter) string {
	mut head_rows := [][]string{}
	mut body_rows := [][]string{}
	mut has_span := false

	// Iterative traversal for thead/tbody/tfoot/tr
	mut row_nodes := []int{}
	mut row_in_thead := []bool{}
	mut stack_idx := [table_idx]
	mut stack_head := [false]
	for stack_idx.len > 0 {
		if !meter.charge_scan(1, 0) {
			break
		}
		cur := stack_idx[stack_idx.len - 1]
		in_h := stack_head[stack_head.len - 1]
		stack_idx.delete_last()
		stack_head.delete_last()
		node := arena.nodes[cur]
		if cur != table_idx && node.tag == 'table' {
			continue
		}
		if node.tag == 'tr' {
			row_nodes << cur
			row_in_thead << in_h
			continue
		}
		next_h := in_h || node.tag == 'thead'
		mut c := node.first_child
		mut kids := []int{}
		for c >= 0 {
			if !meter.charge_scan(1, 0) {
				break
			}
			if arena.nodes[c].kind == .element {
				kids << c
			}
			c = arena.nodes[c].next_sibling
		}
		for k := kids.len - 1; k >= 0; k-- {
			stack_idx << kids[k]
			stack_head << next_h
		}
	}

	mut max_cols := 0
	for ri, r_idx in row_nodes {
		if meter.exhausted {
			break
		}
		mut cells := []string{}
		mut all_th := true
		mut c := arena.nodes[r_idx].first_child
		for c >= 0 {
			if !meter.charge_scan(1, 0) {
				break
			}
			cn := arena.nodes[c]
			if cn.kind == .element && (cn.tag == 'td' || cn.tag == 'th') {
				if cn.tag != 'th' {
					all_th = false
				}
				cs := saturating_span_parse(cn.attrs['colspan'] or { '1' })
				rs := saturating_span_parse(cn.attrs['rowspan'] or { '1' })
				if cs > 1 || rs > 1 {
					has_span = true
				}
				cells << escape_gfm_cell(collect_plain_text_iterative(arena, c, mut meter))
			}
			c = cn.next_sibling
		}
		if cells.len == 0 {
			continue
		}
		if cells.len > md_max_table_cols {
			cells = cells[..md_max_table_cols].clone()
		}
		if cells.len > max_cols {
			max_cols = cells.len
		}
		if row_in_thead[ri] || (head_rows.len == 0 && body_rows.len == 0 && all_th) {
			head_rows << cells
		} else {
			body_rows << cells
		}
	}

	if max_cols == 0 {
		return ''
	}
	rem_out := meter.max_out_bytes - meter.out_bytes
	if rem_out <= 0 {
		meter.exhausted = true
		return ''
	}
	mut sb := strings.new_builder(if rem_out < 256 { rem_out } else { 256 })
	if has_span {
		// Safe plain-row fallback when spanned cells prevent faithful GFM alignment.
		for r in head_rows {
			line := r.join(' | ') + '\n'
			if sb.len + line.len > rem_out {
				meter.exhausted = true
				break
			}
			sb.write_string(line)
		}
		for r in body_rows {
			if meter.exhausted {
				break
			}
			line := r.join(' | ') + '\n'
			if sb.len + line.len > rem_out {
				meter.exhausted = true
				break
			}
			sb.write_string(line)
		}
		return sb.str().trim_space()
	}
	// Synthesize empty header row if <thead> was absent
	header := if head_rows.len > 0 { head_rows[0] } else { []string{len: max_cols, init: ''} }
	if !write_gfm_row_bounded(mut sb, header, max_cols, rem_out) {
		meter.exhausted = true
		return sb.str().trim_space()
	}
	sep := '|' + ' --- |'.repeat(max_cols) + '\n'
	if sb.len + sep.len > rem_out {
		meter.exhausted = true
		return sb.str().trim_space()
	}
	sb.write_string(sep)
	if head_rows.len > 1 {
		for r in head_rows[1..] {
			if !write_gfm_row_bounded(mut sb, r, max_cols, rem_out) {
				meter.exhausted = true
				return sb.str().trim_space()
			}
		}
	}
	for r in body_rows {
		if !write_gfm_row_bounded(mut sb, r, max_cols, rem_out) {
			meter.exhausted = true
			return sb.str().trim_space()
		}
	}
	return sb.str().trim_space()
}

fn write_gfm_row_bounded(mut sb strings.Builder, cells []string, cols int, max_bytes int) bool {
	mut need := 2
	for i in 0 .. cols {
		cell_len := if i < cells.len { cells[i].len } else { 0 }
		need += cell_len + 3
	}
	if sb.len + need > max_bytes {
		return false
	}
	sb.write_u8(`|`)
	for i in 0 .. cols {
		cell := if i < cells.len { cells[i] } else { '' }
		sb.write_u8(` `)
		sb.write_string(cell)
		sb.write_string(' |')
	}
	sb.write_u8(`\n`)
	return true
}

struct MdWriter {
mut:
	sb          strings.Builder
	content_rev int
	at_line_mid bool
	last_byte   u8
	meter       &MdCostMeter = unsafe { nil }
}

fn (mut w MdWriter) write_visible(s string) {
	if s.len == 0 {
		return
	}
	if w.meter != unsafe { nil } && !w.meter.charge_out(s.len) {
		return
	}
	w.sb.write_string(s)
	for b in s.bytes() {
		if !is_ascii_space(b) {
			w.content_rev++
			break
		}
	}
	w.last_byte = s[s.len - 1]
	w.at_line_mid = w.last_byte != `\n`
}

fn (mut w MdWriter) write_structural(s string) {
	if s.len == 0 {
		return
	}
	if w.meter != unsafe { nil } && !w.meter.charge_out(s.len) {
		return
	}
	w.sb.write_string(s)
	w.last_byte = s[s.len - 1]
	w.at_line_mid = w.last_byte != `\n`
}

fn (w &MdWriter) needs_word_space() bool {
	return w.at_line_mid && w.last_byte != ` ` && w.last_byte != `\n` && w.last_byte != `[`
		&& w.last_byte != `*` && w.last_byte != 96
}

fn (mut w MdWriter) ensure_blank_line() {
	if w.sb.len == 0 {
		return
	}
	if w.at_line_mid {
		if w.meter != unsafe { nil } && !w.meter.charge_out(2) {
			return
		}
		w.sb.write_string('\n\n')
		w.at_line_mid = false
		w.last_byte = `\n`
	} else {
		if w.meter != unsafe { nil } && !w.meter.charge_out(1) {
			return
		}
		w.sb.write_u8(`\n`)
		w.last_byte = `\n`
	}
}

enum MdTaskKind {
	visit
	children_next
	fallback
	close_block
	close_link
	close_inline
	pop_list
}

struct MdTask {
	kind  MdTaskKind
	node  int
	mark  int
	text  string
	depth int
}

fn extract_code_lang(arena &HtmlArena, pre_idx int) string {
	// Check class="language-xyz" on <pre> or its first <code> child
	for idx in [pre_idx, arena.nodes[pre_idx].first_child] {
		if idx < 0 || idx >= arena.nodes.len {
			continue
		}
		cls := arena.nodes[idx].attrs['class'] or { '' }
		for tok in cls.split(' ') {
			t := tok.trim_space()
			if t.starts_with('language-') && t.len > 9 {
				return t[9..]
			}
			if t.starts_with('lang-') && t.len > 5 {
				return t[5..]
			}
		}
	}
	return ''
}

fn is_safe_anchor_id(id string) bool {
	if id.len == 0 || id.len > 128 {
		return false
	}
	for b in id.bytes() {
		ok := (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
			|| b == `_` || b == `.` || b == `:` || b == `-`
		if !ok {
			return false
		}
	}
	return true
}

fn sanitize_markdown_href(raw_href string) string {
	trimmed := raw_href.trim_space()
	if trimmed.len == 0 || trimmed.starts_with('#') {
		return ''
	}
	// Strip ASCII control chars <= 0x20 when inspecting scheme to defeat obfuscated
	// schemes such as "java\tscript:" or "\x01javascript:".
	mut probe_sb := strings.new_builder(trimmed.len)
	for b in trimmed.bytes() {
		if b > 0x20 {
			probe_sb.write_u8(b)
		}
	}
	probe := probe_sb.str().to_lower()
	if probe.len == 0 {
		return ''
	}
	if !(probe.starts_with('http://') || probe.starts_with('https://') || probe.starts_with('mailto:')) {
		// Allow only scheme-less relative URLs (no ':' before '/', '?', or '#').
		mut has_scheme_colon := false
		for b in probe.bytes() {
			if b == `:` {
				has_scheme_colon = true
				break
			}
			if b == `/` || b == `?` || b == `#` {
				break
			}
		}
		if has_scheme_colon {
			return ''
		}
	}
	mut out := strings.new_builder(trimmed.len + 8)
	for b in trimmed.bytes() {
		if b < 0x20 || b == 0x7f {
			continue
		}
		if b == ` ` {
			out.write_string('%20')
		} else if b == `(` {
			out.write_string('%28')
		} else if b == `)` {
			out.write_string('%29')
		} else {
			out.write_u8(b)
		}
	}
	return out.str()
}

// html_to_markdown_synth converts raw HTML into clean Markdown using a zero-recursion
// iterative task stack with watermark fallbacks, hidden-JSON pruning, dynamic code
// fences, safe GFM tables, referenced-only anchor preservation, and dual cost metering.
pub fn html_to_markdown_synth(raw_html string) string {
	mut meter := &MdCostMeter{}
	return html_to_markdown_synth_with_meter(raw_html, mut meter)
}

fn html_to_markdown_synth_with_meter(raw_html string, mut meter MdCostMeter) string {
	if raw_html.trim_space().len == 0 {
		return ''
	}
	arena := parse_html_to_arena(raw_html, mut meter)
	if meter.exhausted {
		return ''
	}
	referenced_ids := collect_referenced_anchors(&arena, mut meter)
	if meter.exhausted {
		return ''
	}
	mut w := MdWriter{
		sb:    strings.new_builder(if raw_html.len > 4096 { 4096 } else { raw_html.len })
		meter: meter
	}
	mut list_stack := []MdListState{}
	mut tasks := []MdTask{cap: 128}
	tasks << MdTask{
		kind:  .visit
		node:  0
		depth: 0
	}

	for tasks.len > 0 {
		if !meter.charge_conv(1) {
			break
		}
		task := tasks[tasks.len - 1]
		tasks.delete_last()

		match task.kind {
			.fallback {
				if w.content_rev == task.mark && task.text.len > 0 {
					w.write_visible(task.text)
				}
			}
			.close_block {
				if task.text.len > 0 {
					w.write_structural(task.text)
				}
				w.ensure_blank_line()
			}
			.pop_list {
				if list_stack.len > 0 {
					list_stack.delete_last()
				}
			}
			.close_inline {
				if task.text.len > 0 {
					w.write_structural(task.text)
				}
			}
			.close_link {
				if w.content_rev > task.mark && task.text.len > 0 {
					w.write_structural('](${task.text})')
				} else if w.content_rev > task.mark {
					w.write_structural(']')
				} else if task.text.len > 0 {
					w.write_visible(task.text)
					w.write_structural('](${task.text})')
				} else {
					w.write_structural(']')
				}
			}
			.children_next {
				if task.node < 0 || task.node >= arena.nodes.len {
					continue
				}
				next_sib := arena.nodes[task.node].next_sibling
				if next_sib >= 0 {
					tasks << MdTask{
						kind:  .children_next
						node:  next_sib
						depth: task.depth
					}
				}
				tasks << MdTask{
					kind:  .visit
					node:  task.node
					depth: task.depth
				}
			}
			.visit {
				if task.node < 0 || task.node >= arena.nodes.len {
					continue
				}
				node := arena.nodes[task.node]
				if node.kind == .document {
					if node.first_child >= 0 {
						tasks << MdTask{
							kind:  .children_next
							node:  node.first_child
							depth: task.depth + 1
						}
					}
					continue
				}
				if node.kind == .text {
					if !meter.charge_scan(1, node.text.len) {
						break
					}
					decoded := collapse_whitespace(decode_html_entities(node.text))
					if decoded.len > 0 {
						if w.needs_word_space() {
							w.write_structural(' ')
						}
						w.write_visible(decoded)
					}
					continue
				}
				// Element node
				tag := node.tag
				if is_raw_text_html_tag(tag) || tag == 'head' || tag == 'template' {
					continue
				}
				if is_nonrendered_serialized_state(&arena, task.node) {
					continue
				}
				// Referenced-only anchor preservation (strict safe ID allowlist)
				if id_val := node.attrs['id'] {
					if is_safe_anchor_id(id_val) && id_val in referenced_ids {
						w.write_structural('<span id="${id_val}"></span>')
					}
				}
				// Special self-contained elements
				if tag == 'pre' {
					code_txt := collect_code_text_iterative(&arena, task.node, mut meter).trim('\r\n')
					if meter.exhausted {
						break
					}
					lang := extract_code_lang(&arena, task.node)
					fence, clean_lang := compute_code_fence(code_txt, lang)
					w.ensure_blank_line()
					cur_indent := if list_stack.len > 1 { list_stack[list_stack.len - 1].indent } else { '' }
					w.write_structural('${cur_indent}${fence}${clean_lang}\n')
					if code_txt.len > 0 {
						if cur_indent.len > 0 {
							w.write_structural(cur_indent)
						}
						write_indented_lines(mut w, code_txt, cur_indent)
					}
					w.write_structural('\n${cur_indent}${fence}\n\n')
					continue
				}
				if tag == 'table' {
					tbl := render_gfm_table_iterative(&arena, task.node, mut meter)
					if meter.exhausted {
						break
					}
					if tbl.len > 0 {
						w.ensure_blank_line()
						w.write_visible(tbl)
						w.ensure_blank_line()
					}
					continue
				}
				if tag == 'svg' {
					// Emit fallback label (aria-label / title / <title>) without dumping raw SVG paths
					lbl := extract_fallback_label(&arena, task.node, mut meter)
					if meter.exhausted {
						break
					}
					if lbl.len > 0 {
						if w.at_line_mid {
							w.write_structural(' ')
						}
						w.write_visible(lbl)
					}
					continue
				}
				if tag == 'br' {
					if list_stack.len > 1 {
						cur_indent := list_stack[list_stack.len - 1].indent
						if !guard_bullet_indent_cost(mut meter, cur_indent.len, 1)
							|| !meter.charge_out(1) {
							break
						}
						w.sb.write_u8(`\n`)
						w.sb.write_string(cur_indent)
						w.last_byte = cur_indent[cur_indent.len - 1]
						w.at_line_mid = true
					} else {
						w.write_structural('\n')
					}
					continue
				}
				if tag == 'hr' {
					w.ensure_blank_line()
					w.write_structural('---\n\n')
					continue
				}
				if tag == 'img' {
					alt := collapse_whitespace(node.attrs['alt'] or {
						node.attrs['aria-label'] or { node.attrs['title'] or { '' } }
					})
					if alt.len > 0 {
						if w.at_line_mid {
							w.write_structural(' ')
						}
						w.write_visible(alt)
					}
					continue
				}
				// Block & inline formatting prefixes + unwind tasks
				mut fallback_label := ''
				if is_widget_fallback_element(&node) {
					fallback_label = extract_fallback_label(&arena, task.node, mut meter)
					if meter.exhausted {
						break
					}
				}
				before_rev := w.content_rev

				if tag in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6'] {
					level := int(tag[1] - `0`)
					w.ensure_blank_line()
					w.write_structural(strings.repeat(`#`, level) + ' ')
					tasks << MdTask{
						kind: .close_block
					}
				} else if tag == 'p' || tag == 'div' || tag == 'section' || tag == 'article'
					|| tag == 'main' || tag == 'header' || tag == 'footer' {
					w.ensure_blank_line()
					tasks << MdTask{
						kind: .close_block
					}
				} else if tag == 'ul' || tag == 'ol' {
					ordered := tag == 'ol'
					start_idx := if ordered { parse_strict_ascii_ol_start(node.attrs['start'] or { '' }) } else { 1 }
					depth_spaces := list_stack.len * 2
					if depth_spaces > meter.max_out_bytes {
						meter.out_bytes = meter.max_out_bytes
						meter.exhausted = true
						break
					}
					indent_str := if depth_spaces > 0 { strings.repeat(` `, depth_spaces) } else { '' }
					list_stack << MdListState{ ordered: ordered, indent: indent_str, next_idx: start_idx }
					tasks << MdTask{ kind: .pop_list }
				} else if tag == 'li' {
					if w.at_line_mid {
						w.write_structural('\n')
					}
					if list_stack.len > 0 {
						li_idx := list_stack.len - 1
						marker := if list_stack[li_idx].ordered {
							idx := list_stack[li_idx].next_idx
							list_stack[li_idx].next_idx++
							'${idx}. '
						} else {
							'- '
						}
						if list_stack[li_idx].indent.len > 0 {
							w.write_structural(list_stack[li_idx].indent)
						}
						w.write_structural(marker)
					} else {
						w.write_structural('- ')
					}
					tasks << MdTask{ kind: .close_inline, text: '\n' }
				} else if tag == 'blockquote' {
					w.ensure_blank_line()
					w.write_structural('> ')
					tasks << MdTask{
						kind: .close_block
					}
				} else if tag == 'code' {
					if w.at_line_mid {
						w.write_structural(' ')
					}
					w.write_structural('`')
					tasks << MdTask{
						kind: .close_inline
						text: '`'
					}
				} else if tag == 'strong' || tag == 'b' {
					if w.at_line_mid {
						w.write_structural(' ')
					}
					w.write_structural('**')
					tasks << MdTask{
						kind: .close_inline
						text: '**'
					}
				} else if tag == 'em' || tag == 'i' {
					if w.at_line_mid {
						w.write_structural(' ')
					}
					w.write_structural('*')
					tasks << MdTask{
						kind: .close_inline
						text: '*'
					}
				} else if tag == 'a' {
					href := sanitize_markdown_href(node.attrs['href'] or { '' })
					if href.len > 0 {
						if w.needs_word_space() {
							w.write_structural(' ')
						}
						w.write_structural('[')
						tasks << MdTask{
							kind: .close_link
							mark: before_rev
							text: href
						}
					}
				}

				if fallback_label.len > 0 {
					tasks << MdTask{
						kind: .fallback
						mark: before_rev
						text: fallback_label
					}
				}
				if node.first_child >= 0 {
					tasks << MdTask{
						kind:  .children_next
						node:  node.first_child
						depth: task.depth + 1
					}
				}
			}
		}
	}

	return normalize_markdown_newlines(w.sb.str())
}

fn normalize_markdown_newlines(s string) string {
	lines := s.split('\n')
	mut out := []string{cap: lines.len}
	mut blank_run := 0
	for line in lines {
		trimmed_r := line.trim_right(' \t\r')
		if trimmed_r.len == 0 {
			blank_run++
			if blank_run <= 1 && out.len > 0 {
				out << ''
			}
		} else {
			blank_run = 0
			out << trimmed_r
		}
	}
	return out.join('\n').trim_space()
}
