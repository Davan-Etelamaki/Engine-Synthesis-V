// tools/ui_gate/dom_parser.v — Recursive HTML/SVG tokenizer, entity decoder, DOM tree builder,
// SVG security analyzer, and bidi/invisible Unicode spoof scanner (pure V, zero regex stubs).
module main

import strings

pub enum DomNodeType {
	element  = 1
	text     = 3
	cdata    = 4
	comment  = 8
	document = 9
}

pub struct DomAttr {
pub mut:
	name  string
	value string
}

@[heap]
pub struct DomNode {
pub mut:
	node_type  DomNodeType = .element
	tag_name   string
	text       string
	line       int = 1
	attrs      []DomAttr
	children   []&DomNode
	parent     &DomNode = unsafe { nil }
	self_close bool
}

@[heap]
pub struct DomDoc {
pub mut:
	root     &DomNode = unsafe { nil }
	doc_elem &DomNode = unsafe { nil }
	errors   []string
	has_dtd  bool
	has_pi   bool
}

pub struct SpoofFinding {
pub:
	label string
	line  int
	col   int
	rune  u32
	kind  string
}

const html_void_elements = [
	'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param',
	'source', 'track', 'wbr',
]

const html_raw_text_elements = ['script', 'style', 'textarea', 'title']

const svg_blocked_elements = [
	'script', 'foreignobject', 'animate', 'animatetransform', 'animatemotion', 'set',
	'use', 'iframe', 'object', 'embed', 'link', 'meta', 'style', 'base', 'form', 'input',
	'audio', 'video', 'image',
]

fn is_ascii_space(b u8) bool {
	return b == ` ` || b == `\t` || b == `\n` || b == `\r` || b == `\f`
}

fn is_name_start(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || b == `_` || b == `:`
}

fn is_name_char(b u8) bool {
	return is_name_start(b) || (b >= `0` && b <= `9`) || b == `-` || b == `.`
}

fn is_void_element(tag_low string) bool {
	return tag_low in html_void_elements
}

fn is_raw_text_element(tag_low string) bool {
	return tag_low in html_raw_text_elements
}

fn decode_codepoint_utf8(cp u32) string {
	if cp == 0 || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF) {
		return '\uFFFD'
	}
	return rune(cp).str()
}

fn parse_radix_u32(s string, base u32) (u32, bool) {
	if s.len == 0 {
		return 0, false
	}
	mut val := u32(0)
	for b in s.bytes() {
		mut d := u32(0)
		if b >= `0` && b <= `9` {
			d = u32(b - `0`)
		} else if base == 16 && b >= `a` && b <= `f` {
			d = u32(10 + b - `a`)
		} else if base == 16 && b >= `A` && b <= `F` {
			d = u32(10 + b - `A`)
		} else {
			return 0, false
		}
		if d >= base || val > (u32(0x10FFFF) - d) / base {
			return 0, false
		}
		val = val * base + d
	}
	return val, true
}

pub fn decode_html_entities(raw string) string {
	if !raw.contains('&') {
		return raw
	}
	mut sb := strings.new_builder(raw.len)
	mut i := 0
	for i < raw.len {
		if raw[i] != `&` {
			sb.write_u8(raw[i])
			i++
			continue
		}
		semi := raw.index_after(';', i + 1) or { -1 }
		if semi < 0 || semi - i > 16 {
			sb.write_u8(raw[i])
			i++
			continue
		}
		ent := raw[i + 1..semi]
		low := ent.to_lower()
		mut decoded := ''
		mut ok := true
		if low.starts_with('#x') && low.len > 2 {
			cp, parsed := parse_radix_u32(low[2..], 16)
			if parsed {
				decoded = decode_codepoint_utf8(cp)
			} else {
				ok = false
			}
		} else if low.starts_with('#') && low.len > 1 {
			cp, parsed := parse_radix_u32(low[1..], 10)
			if parsed {
				decoded = decode_codepoint_utf8(cp)
			} else {
				ok = false
			}
		} else {
			match low {
				'amp' { decoded = '&' }
				'lt' { decoded = '<' }
				'gt' { decoded = '>' }
				'quot' { decoded = '"' }
				'apos' { decoded = "'" }
				'nbsp' { decoded = ' ' }
				'tab' { decoded = '\t' }
				'newline' { decoded = '\n' }
				'colon' { decoded = ':' }
				'sol' { decoded = '/' }
				'lpar' { decoded = '(' }
				'rpar' { decoded = ')' }
				'num' { decoded = '#' }
				else { ok = false }
			}
		}
		if ok {
			sb.write_string(decoded)
			i = semi + 1
		} else {
			sb.write_u8(raw[i])
			i++
		}
	}
	return sb.str()
}

fn escape_xml_text(s string) string {
	return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
}

fn escape_xml_attr(s string) string {
	return escape_xml_text(s).replace('"', '&quot;')
}

struct DomParserState {
	src      string
	xml_mode bool
mut:
	pos  int
	line int = 1
	doc  &DomDoc
}

fn (mut p DomParserState) advance_n(n int) {
	end := if p.pos + n <= p.src.len { p.pos + n } else { p.src.len }
	for p.pos < end {
		if p.src[p.pos] == `\n` {
			p.line++
		}
		p.pos++
	}
}

fn (mut p DomParserState) skip_ws() {
	for p.pos < p.src.len && is_ascii_space(p.src[p.pos]) {
		if p.src[p.pos] == `\n` {
			p.line++
		}
		p.pos++
	}
}

fn (mut p DomParserState) read_name() string {
	start := p.pos
	if p.pos < p.src.len && is_name_start(p.src[p.pos]) {
		p.pos++
		for p.pos < p.src.len && is_name_char(p.src[p.pos]) {
			p.pos++
		}
	}
	return p.src[start..p.pos]
}

fn (mut p DomParserState) read_attr_value() (string, bool) {
	p.skip_ws()
	if p.pos >= p.src.len {
		return '', false
	}
	ch := p.src[p.pos]
	if ch == `"` || ch == `'` {
		quote := ch
		p.pos++
		start := p.pos
		for p.pos < p.src.len && p.src[p.pos] != quote {
			if p.src[p.pos] == `\n` {
				p.line++
			}
			p.pos++
		}
		raw := p.src[start..p.pos]
		if p.pos < p.src.len {
			p.pos++
		} else if p.xml_mode {
			p.doc.errors << 'unterminated quoted attribute value at line ${p.line}'
		}
		return decode_html_entities(raw), true
	}
	if p.xml_mode {
		p.doc.errors << 'unquoted attribute value rejected in XML mode at line ${p.line}'
	}
	start := p.pos
	for p.pos < p.src.len && !is_ascii_space(p.src[p.pos]) && p.src[p.pos] != `>`
		&& !(p.src[p.pos] == `/` && p.pos + 1 < p.src.len && p.src[p.pos + 1] == `>`) {
		p.pos++
	}
	return decode_html_entities(p.src[start..p.pos]), true
}

fn (mut p DomParserState) append_child(mut parent DomNode, child &DomNode) {
	mut c := unsafe { child }
	c.parent = parent
	parent.children << c
}

fn (mut p DomParserState) read_raw_text(tag_low string) string {
	start := p.pos
	needle := '</${tag_low}'
	mut scan := p.pos
	for scan < p.src.len {
		lt := p.src.index_after('<', scan) or { break }
		if lt + needle.len <= p.src.len && p.src[lt..lt + needle.len].to_lower() == needle {
			after_pos := lt + needle.len
			if after_pos >= p.src.len || is_ascii_space(p.src[after_pos])
				|| p.src[after_pos] == `>` || p.src[after_pos] == `/` {
				raw := p.src[start..lt]
				p.advance_n(lt - p.pos)
				return raw
			}
		}
		scan = lt + 1
	}
	raw := p.src[start..]
	p.advance_n(p.src.len - p.pos)
	return raw
}

fn (mut p DomParserState) parse_into(mut current DomNode) {
	mut stack := []&DomNode{}
	stack << current
	for p.pos < p.src.len {
		mut top := stack[stack.len - 1]
		if !p.xml_mode && top.node_type == .element && is_raw_text_element(top.tag_name.to_lower()) {
			raw := p.read_raw_text(top.tag_name.to_lower())
			if raw.len > 0 {
				p.append_child(mut top, &DomNode{
					node_type: .text
					text:      raw
					line:      top.line
				})
			}
			if p.pos < p.src.len && p.src[p.pos] == `<` {
				p.advance_n(2)
				_ = p.read_name()
				close_gt := p.src.index_after('>', p.pos) or { p.src.len - 1 }
				p.advance_n(close_gt - p.pos + 1)
				if stack.len > 1 {
					stack.pop()
				}
			}
			continue
		}
		lt := p.src.index_after('<', p.pos) or { -1 }
		if lt < 0 {
			tail := p.src[p.pos..]
			if tail.len > 0 {
				p.append_child(mut top, &DomNode{
					node_type: .text
					text:      decode_html_entities(tail)
					line:      p.line
				})
			}
			p.advance_n(p.src.len - p.pos)
			break
		}
		if lt > p.pos {
			txt_line := p.line
			txt := p.src[p.pos..lt]
			p.advance_n(lt - p.pos)
			p.append_child(mut top, &DomNode{
				node_type: .text
				text:      decode_html_entities(txt)
				line:      txt_line
			})
		}
		if p.pos + 4 <= p.src.len && p.src[p.pos..p.pos + 4] == '<!--' {
			c_line := p.line
			p.advance_n(4)
			end_c := p.src.index_after('-->', p.pos) or { -1 }
			if end_c < 0 {
				p.doc.errors << 'unterminated comment at line ${c_line}'
				p.append_child(mut top, &DomNode{
					node_type: .comment
					text:      p.src[p.pos..]
					line:      c_line
				})
				p.advance_n(p.src.len - p.pos)
				break
			}
			p.append_child(mut top, &DomNode{
				node_type: .comment
				text:      p.src[p.pos..end_c]
				line:      c_line
			})
			p.advance_n(end_c - p.pos + 3)
			continue
		}
		if p.pos + 9 <= p.src.len && p.src[p.pos..p.pos + 9] == '<![CDATA[' {
			cd_line := p.line
			p.advance_n(9)
			end_cd := p.src.index_after(']]>', p.pos) or { -1 }
			if end_cd < 0 {
				p.doc.errors << 'unterminated CDATA section at line ${cd_line}'
				p.advance_n(p.src.len - p.pos)
				break
			}
			p.append_child(mut top, &DomNode{
				node_type: .cdata
				text:      p.src[p.pos..end_cd]
				line:      cd_line
			})
			p.advance_n(end_cd - p.pos + 3)
			continue
		}
		if p.pos + 2 <= p.src.len && p.src[p.pos..p.pos + 2] == '<?' {
			p.doc.has_pi = true
			p.advance_n(2)
			end_pi := p.src.index_after('?>', p.pos) or { -1 }
			if end_pi < 0 {
				p.doc.errors << 'unterminated processing instruction at line ${p.line}'
				break
			}
			p.advance_n(end_pi - p.pos + 2)
			continue
		}
		if p.pos + 2 <= p.src.len && p.src[p.pos..p.pos + 2] == '<!' {
			p.doc.has_dtd = true
			p.advance_n(2)
			mut depth := 1
			for p.pos < p.src.len && depth > 0 {
				ch := p.src[p.pos]
				if ch == `\n` {
					p.line++
				} else if ch == `<` {
					depth++
				} else if ch == `>` {
					depth--
				}
				p.pos++
			}
			continue
		}
		if p.pos + 2 <= p.src.len && p.src[p.pos..p.pos + 2] == '</' {
			close_line := p.line
			p.advance_n(2)
			close_name := p.read_name()
			close_low := close_name.to_lower()
			p.skip_ws()
			if p.pos < p.src.len && p.src[p.pos] == `>` {
				p.pos++
			} else if p.xml_mode {
				p.doc.errors << 'malformed closing tag </${close_name}> at line ${close_line}'
			}
			if close_name.len == 0 {
				continue
			}
			if p.xml_mode {
				if stack.len <= 1 || stack[stack.len - 1].tag_name != close_name {
					p.doc.errors << 'mismatched closing tag </${close_name}> at line ${close_line}'
					continue
				}
				stack.pop()
				continue
			}
			mut match_idx := -1
			for idx := stack.len - 1; idx >= 1; idx-- {
				if stack[idx].tag_name.to_lower() == close_low {
					match_idx = idx
					break
				}
			}
			if match_idx >= 1 {
				for stack.len > match_idx {
					stack.pop()
				}
			}
			continue
		}
		tag_line := p.line
		p.advance_n(1)
		tag_name := p.read_name()
		if tag_name.len == 0 {
			p.append_child(mut top, &DomNode{
				node_type: .text
				text:      '<'
				line:      tag_line
			})
			continue
		}
		mut node := &DomNode{
			node_type: .element
			tag_name:  tag_name
			line:      tag_line
		}
		mut closed := false
		for p.pos < p.src.len {
			p.skip_ws()
			if p.pos >= p.src.len {
				if p.xml_mode {
					p.doc.errors << 'unterminated start tag <${tag_name}> at line ${tag_line}'
				}
				break
			}
			if p.src[p.pos] == `>` {
				p.pos++
				closed = true
				break
			}
			if p.src[p.pos] == `/` && p.pos + 1 < p.src.len && p.src[p.pos + 1] == `>` {
				node.self_close = true
				p.pos += 2
				closed = true
				break
			}
			attr_name := p.read_name()
			if attr_name.len == 0 {
				if p.xml_mode {
					p.doc.errors << 'invalid attribute syntax in <${tag_name}> at line ${p.line}'
				}
				p.advance_n(1)
				continue
			}
			p.skip_ws()
			mut attr_val := ''
			if p.pos < p.src.len && p.src[p.pos] == `=` {
				p.pos++
				val, _ := p.read_attr_value()
				attr_val = val
			} else if p.xml_mode {
				p.doc.errors << 'attribute ${attr_name} missing value in <${tag_name}> at line ${p.line}'
			}
			node.attrs << DomAttr{
				name:  attr_name
				value: attr_val
			}
		}
		if !closed && p.xml_mode {
			p.doc.errors << 'unclosed element <${tag_name}> at line ${tag_line}'
		}
		p.append_child(mut top, node)
		if p.doc.doc_elem == unsafe { nil } && voidptr(top) == voidptr(p.doc.root) {
			p.doc.doc_elem = node
		}
		tag_low := tag_name.to_lower()
		if !node.self_close && (p.xml_mode || !is_void_element(tag_low)) {
			stack << node
		}
	}
	if p.xml_mode && stack.len > 1 {
		for idx := stack.len - 1; idx >= 1; idx-- {
			p.doc.errors << 'unclosed element <${stack[idx].tag_name}> opened at line ${stack[idx].line}'
		}
	}
}

pub fn parse_html(markup string) &DomDoc {
	mut root := &DomNode{
		node_type: .document
		tag_name:  '#document'
	}
	mut doc := &DomDoc{
		root: root
	}
	mut p := DomParserState{
		src:      markup
		xml_mode: false
		doc:      doc
	}
	p.parse_into(mut root)
	return doc
}

pub fn parse_svg(markup string) &DomDoc {
	mut root := &DomNode{
		node_type: .document
		tag_name:  '#document'
	}
	mut doc := &DomDoc{
		root: root
	}
	mut p := DomParserState{
		src:      markup
		xml_mode: true
		doc:      doc
	}
	p.parse_into(mut root)
	if doc.doc_elem == unsafe { nil } {
		doc.errors << 'missing root element in SVG'
	} else if doc.doc_elem.tag_name.to_lower() != 'svg' {
		doc.errors << 'root element must be <svg>, got <${doc.doc_elem.tag_name}>'
	}
	return doc
}

pub fn (n &DomNode) node_name() string {
	return match n.node_type {
		.element { n.tag_name }
		.text { '#text' }
		.cdata { '#cdata-section' }
		.comment { '#comment' }
		.document { '#document' }
	}
}

pub fn (n &DomNode) element_children() []&DomNode {
	mut out := []&DomNode{}
	for c in n.children {
		if c.node_type == .element {
			out << c
		}
	}
	return out
}

pub fn (n &DomNode) get_attribute(name string) string {
	want := name.to_lower()
	for a in n.attrs {
		if a.name.to_lower() == want {
			return a.value
		}
	}
	return ''
}

pub fn (n &DomNode) has_attribute(name string) bool {
	want := name.to_lower()
	for a in n.attrs {
		if a.name.to_lower() == want {
			return true
		}
	}
	return false
}

pub fn (mut n DomNode) set_attribute(name string, value string) {
	want := name.to_lower()
	for i := 0; i < n.attrs.len; i++ {
		if n.attrs[i].name.to_lower() == want {
			n.attrs[i].value = value
			return
		}
	}
	n.attrs << DomAttr{
		name:  name
		value: value
	}
}

pub fn (mut n DomNode) remove_attribute(name string) {
	want := name.to_lower()
	mut kept := []DomAttr{cap: n.attrs.len}
	for a in n.attrs {
		if a.name.to_lower() != want {
			kept << a
		}
	}
	n.attrs = kept
}

pub fn (mut n DomNode) remove() {
	if n.parent == unsafe { nil } {
		return
	}
	mut par := n.parent
	self_ptr := voidptr(n)
	mut kept := []&DomNode{cap: par.children.len}
	for c in par.children {
		if voidptr(c) != self_ptr {
			kept << c
		}
	}
	par.children = kept
	n.parent = unsafe { nil }
}

pub fn (n &DomNode) text_content() string {
	if n.node_type == .text || n.node_type == .cdata {
		return n.text
	}
	if n.node_type == .comment {
		return ''
	}
	mut sb := strings.new_builder(32)
	for c in n.children {
		if c.node_type == .text || c.node_type == .cdata {
			sb.write_string(c.text)
		} else if c.node_type == .element {
			sb.write_string(c.text_content())
		}
	}
	return sb.str()
}

pub fn (n &DomNode) inner_html() string {
	mut sb := strings.new_builder(64)
	for c in n.children {
		sb.write_string(c.outer_html())
	}
	return sb.str()
}

pub fn (n &DomNode) outer_html() string {
	return match n.node_type {
		.text {
			escape_xml_text(n.text)
		}
		.cdata {
			'<![CDATA[${n.text}]]>'
		}
		.comment {
			'<!--${n.text}-->'
		}
		.document {
			n.inner_html()
		}
		.element {
			mut sb := strings.new_builder(64)
			sb.write_u8(`<`)
			sb.write_string(n.tag_name)
			for a in n.attrs {
				sb.write_u8(` `)
				sb.write_string(a.name)
				sb.write_string('="')
				sb.write_string(escape_xml_attr(a.value))
				sb.write_u8(`"`)
			}
			if n.self_close && n.children.len == 0 {
				sb.write_string('/>')
				return sb.str()
			}
			sb.write_u8(`>`)
			if is_void_element(n.tag_name.to_lower()) && n.children.len == 0 {
				return sb.str()
			}
			for c in n.children {
				sb.write_string(c.outer_html())
			}
			sb.write_string('</')
			sb.write_string(n.tag_name)
			sb.write_u8(`>`)
			sb.str()
		}
	}
}

pub fn (n &DomNode) serialize_xml() string {
	return n.outer_html()
}

fn node_matches_simple(n &DomNode, part string) bool {
	if n.node_type != .element || part.len == 0 {
		return false
	}
	if part.starts_with('#') {
		return n.get_attribute('id') == part[1..]
	}
	if part.starts_with('.') {
		want_cls := part[1..]
		for tok in n.get_attribute('class').split(' ') {
			if tok.trim_space() == want_cls {
				return true
			}
		}
		return false
	}
	if dot := part.index('.') {
		tag := part[..dot].to_lower()
		cls := part[dot + 1..]
		if tag.len > 0 && n.tag_name.to_lower() != tag {
			return false
		}
		return node_matches_simple(n, '.${cls}')
	}
	if hash := part.index('#') {
		tag := part[..hash].to_lower()
		id := part[hash + 1..]
		if tag.len > 0 && n.tag_name.to_lower() != tag {
			return false
		}
		return n.get_attribute('id') == id
	}
	return n.tag_name.to_lower() == part.to_lower()
}

fn collect_matching_nodes(n &DomNode, sel string, mut out []&DomNode) {
	for c in n.children {
		if c.node_type == .element {
			if node_matches_simple(c, sel) {
				out << c
			}
			collect_matching_nodes(c, sel, mut out)
		}
	}
}

pub fn (n &DomNode) query_selector_all(selector string) []&DomNode {
	mut out := []&DomNode{}
	for raw_grp in selector.split(',') {
		grp := raw_grp.trim_space()
		if grp.len == 0 {
			continue
		}
		parts := grp.split(' ').filter(it.trim_space().len > 0)
		if parts.len == 0 {
			continue
		}
		mut cur := []&DomNode{}
		collect_matching_nodes(n, parts[0], mut cur)
		for idx := 1; idx < parts.len; idx++ {
			mut next := []&DomNode{}
			for cand in cur {
				collect_matching_nodes(cand, parts[idx], mut next)
			}
			cur = next.clone()
		}
		for hit in cur {
			out << hit
		}
	}
	return out
}

pub fn (n &DomNode) query_selector(selector string) ?&DomNode {
	hits := n.query_selector_all(selector)
	if hits.len > 0 {
		return hits[0]
	}
	return none
}

pub fn (d &DomDoc) query_selector_all(selector string) []&DomNode {
	return d.root.query_selector_all(selector)
}

pub fn (d &DomDoc) query_selector(selector string) ?&DomNode {
	return d.root.query_selector(selector)
}

fn classify_spoof_rune(r rune) string {
	code := u32(r)
	if (code >= 0x202A && code <= 0x202E) || (code >= 0x2066 && code <= 0x2069) {
		return 'bidi_override'
	}
	if (code >= 0x200B && code <= 0x200F) || code == 0xFEFF {
		return 'zero_width_invisible'
	}
	return ''
}

pub fn scan_spoof_unicode(content string, label string) []SpoofFinding {
	mut findings := []SpoofFinding{}
	runes := content.runes()
	mut line := 1
	mut col := 1
	for r in runes {
		if r == `\n` {
			line++
			col = 1
			continue
		}
		kind := classify_spoof_rune(r)
		if kind.len > 0 {
			findings << SpoofFinding{
				label: label
				line:  line
				col:   col
				rune:  u32(r)
				kind:  kind
			}
		}
		col++
	}
	return findings
}

fn strip_controls_and_ws(s string) string {
	mut sb := strings.new_builder(s.len)
	for r in s.runes() {
		code := u32(r)
		if code <= 0x20 || (code >= 0x7F && code <= 0x9F) || classify_spoof_rune(r).len > 0 {
			continue
		}
		sb.write_string(r.str())
	}
	return sb.str().to_lower()
}

fn check_css_urls_local_only(val string, attr_name string, line int, mut findings []string) {
	low := val.to_lower()
	mut idx := 0
	for idx < low.len {
		pos := low.index_after('url', idx) or { break }
		mut p := pos + 3
		for p < low.len && is_ascii_space(low[p]) {
			p++
		}
		if p >= low.len || low[p] != `(` {
			idx = pos + 3
			continue
		}
		close_p := low.index_after(')', p + 1) or { -1 }
		if close_p < 0 {
			findings << 'unterminated url() in ${attr_name} at line ${line}'
			break
		}
		mut inner := val[p + 1..close_p].trim_space()
		if inner.len >= 2 && ((inner[0] == `'` && inner[inner.len - 1] == `'`)
			|| (inner[0] == `"` && inner[inner.len - 1] == `"`)) {
			inner = inner[1..inner.len - 1].trim_space()
		}
		compact := strip_controls_and_ws(inner)
		if inner.contains('\\') || !compact.starts_with('#') || compact.len < 2 {
			findings << 'non-local url() rejected in ${attr_name} at line ${line}: ${val[pos..close_p + 1]}'
		}
		idx = close_p + 1
	}
}

fn audit_svg_node(n &DomNode, mut findings []string) {
	if n.node_type == .element {
		tag_low := n.tag_name.to_lower()
		if tag_low in svg_blocked_elements {
			findings << 'disallowed SVG element <${n.tag_name}> at line ${n.line}'
		}
		for a in n.attrs {
			a_low := a.name.to_lower()
			val := a.value
			compact := strip_controls_and_ws(val)
			if a_low == 'xml:base' {
				findings << 'disallowed attribute xml:base at line ${n.line}'
			}
			if a_low.starts_with('on') {
				findings << 'event handler attribute ${a.name} rejected at line ${n.line}'
			}
			if val.contains('\\') {
				findings << 'backslash escape rejected in ${a.name} at line ${n.line}'
			}
			for sf in scan_spoof_unicode(val, '${n.tag_name}@${a.name}') {
				findings << 'spoof unicode U+${sf.rune:04X} (${sf.kind}) in ${a.name} at line ${n.line}'
			}
			if a_low == 'href' || a_low == 'xlink:href' {
				if !compact.starts_with('#') || compact.len < 2 {
					findings << 'non-local ${a.name} rejected at line ${n.line}'
				}
			}
			if a_low == 'style' {
				if compact.contains('@import') || compact.contains('expression(')
					|| compact.contains('behavior:') {
					findings << 'disallowed CSS construct in style at line ${n.line}'
				}
			}
			if compact.contains('url(') {
				check_css_urls_local_only(val, a.name, n.line, mut findings)
			}
			is_safe_xmlns := (a_low == 'xmlns' && val.trim_space() == 'http://www.w3.org/2000/svg')
				|| (a_low == 'xmlns:xlink' && val.trim_space() == 'http://www.w3.org/1999/xlink')
			if !is_safe_xmlns {
				for scheme in ['javascript:', 'vbscript:', 'data:', 'http:', 'https:', 'file:',
					'ftp:', '//'] {
					if compact.contains(scheme) {
						findings << 'disallowed URI scheme ${scheme} in ${a.name} at line ${n.line}'
					}
				}
			}
		}
	} else if n.node_type == .text || n.node_type == .cdata {
		for sf in scan_spoof_unicode(n.text, n.node_name()) {
			findings << 'spoof unicode U+${sf.rune:04X} (${sf.kind}) in text at line ${n.line}'
		}
	}
	for c in n.children {
		audit_svg_node(c, mut findings)
	}
}

pub fn audit_svg_security(markup string) []string {
	mut findings := []string{}
	for sf in scan_spoof_unicode(markup, 'svg') {
		findings << 'spoof unicode U+${sf.rune:04X} (${sf.kind}) at line ${sf.line}:${sf.col}'
	}
	doc := parse_svg(markup)
	if doc.has_dtd {
		findings << 'DTD/ENTITY declaration rejected in SVG'
	}
	if doc.has_pi {
		findings << 'processing instruction rejected in SVG'
	}
	for e in doc.errors {
		findings << 'SVG parse error: ${e}'
	}
	if doc.doc_elem != unsafe { nil } {
		audit_svg_node(doc.doc_elem, mut findings)
	}
	return findings
}
