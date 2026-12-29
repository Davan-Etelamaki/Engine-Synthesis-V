module jinja

import cognition.parser
import json2
import strings

pub enum JValKind {
	j_none
	j_undef
	j_bool
	j_int
	j_float
	j_str
	j_list
	j_dict
}

pub struct JVal {
pub mut:
	kind      JValKind
	b         bool
	i         i64
	f         f64
	s         string
	list      []JVal
	dict      map[string]JVal
	dict_keys []string
}

fn j_none() JVal {
	return JVal{
		kind: .j_none
	}
}

fn j_undef() JVal {
	return JVal{
		kind: .j_undef
	}
}

fn j_bool(v bool) JVal {
	return JVal{
		kind: .j_bool
		b:    v
	}
}

fn j_int(v i64) JVal {
	return JVal{
		kind: .j_int
		i:    v
	}
}

fn j_float(v f64) JVal {
	return JVal{
		kind: .j_float
		f:    v
	}
}

fn j_str(v string) JVal {
	return JVal{
		kind: .j_str
		s:    v
	}
}

fn j_list(items []JVal) JVal {
	return JVal{
		kind: .j_list
		list: items
	}
}

fn j_dict_empty() JVal {
	return JVal{
		kind:      .j_dict
		dict:      map[string]JVal{}
		dict_keys: []string{}
	}
}

const jval_dict_max_entries = 4096

fn (mut v JVal) dict_set(k string, val &JVal) {
	if k !in v.dict {
		if v.dict_keys.len >= jval_dict_max_entries {
			evict := v.dict_keys[0]
			v.dict_keys.delete(0)
			v.dict.delete(evict)
		}
		v.dict_keys << k
	}
	v.dict[k] = *val
}

fn (mut v JVal) dict_set_str(k string, s string) {
	jv := j_str(s)
	v.dict_set(k, &jv)
}

fn (mut v JVal) dict_set_int(k string, i i64) {
	jv := j_int(i)
	v.dict_set(k, &jv)
}

fn (mut v JVal) dict_set_bool(k string, b bool) {
	jv := j_bool(b)
	v.dict_set(k, &jv)
}

fn (v &JVal) is_truthy() bool {
	return match v.kind {
		.j_none, .j_undef { false }
		.j_bool { v.b }
		.j_int { v.i != 0 }
		.j_float { v.f != 0.0 }
		.j_str { v.s.len > 0 }
		.j_list { v.list.len > 0 }
		.j_dict { v.dict.len > 0 }
	}
}

fn (v &JVal) to_str() string {
	return match v.kind {
		.j_none, .j_undef { '' }
		.j_bool { if v.b { 'True' } else { 'False' } }
		.j_int { v.i.str() }
		.j_float { v.f.str() }
		.j_str { v.s }
		.j_list { v.to_json() }
		.j_dict { v.to_json() }
	}
}

fn (v &JVal) to_json() string {
	match v.kind {
		.j_none, .j_undef {
			return 'null'
		}
		.j_bool {
			return if v.b { 'true' } else { 'false' }
		}
		.j_int {
			return v.i.str()
		}
		.j_float {
			return v.f.str()
		}
		.j_str {
			return parser.json_quote_str(v.s)
		}
		.j_list {
			mut sb := strings.new_builder(32)
			sb.write_u8(`[`)
			for idx, elem in v.list {
				if idx > 0 {
					sb.write_string(', ')
				}
				sb.write_string(elem.to_json())
			}
			sb.write_u8(`]`)
			return sb.str()
		}
		.j_dict {
			mut sb := strings.new_builder(64)
			sb.write_u8(`{`)
			mut keys := if v.dict_keys.len > 0 { v.dict_keys } else { v.dict.keys() }
			for idx, k in keys {
				if idx > 0 {
					sb.write_string(', ')
				}
				sb.write_string(parser.json_quote_str(k))
				sb.write_string(': ')
				elem := v.dict[k] or { j_none() }
				sb.write_string(elem.to_json())
			}
			sb.write_u8(`}`)
			return sb.str()
		}
	}
}

fn jval_from_json_any(a json2.Any) JVal {
	match a {
		string {
			return j_str(a)
		}
		bool {
			return j_bool(a)
		}
		int {
			return j_int(i64(a))
		}
		i64 {
			return j_int(a)
		}
		f64 {
			return j_float(a)
		}
		f32 {
			return j_float(f64(a))
		}
		json2.Null {
			return j_none()
		}
		[]json2.Any {
			mut items := []JVal{cap: a.len}
			for elem in a {
				items << jval_from_json_any(elem)
			}
			return j_list(items)
		}
		map[string]json2.Any {
			mut d := j_dict_empty()
			mut ks := a.keys()
			ks.sort()
			for k in ks {
				jv := jval_from_json_any(a[k] or { json2.null })
				d.dict_set(k, &jv)
			}
			return d
		}
		else {
			return j_str(a.str())
		}
	}
}

fn jval_eq(a &JVal, b &JVal) bool {
	if a.kind == .j_int && b.kind == .j_float {
		return f64(a.i) == b.f
	}
	if a.kind == .j_float && b.kind == .j_int {
		return a.f == f64(b.i)
	}
	if a.kind != b.kind {
		return false
	}
	return match a.kind {
		.j_none, .j_undef { true }
		.j_bool { a.b == b.b }
		.j_int { a.i == b.i }
		.j_float { a.f == b.f }
		.j_str { a.s == b.s }
		.j_list { a.to_json() == b.to_json() }
		.j_dict { a.to_json() == b.to_json() }
	}
}

fn jval_cmp(a &JVal, b &JVal) int {
	if a.kind == .j_int && b.kind == .j_int {
		return if a.i < b.i { -1 } else if a.i > b.i { 1 } else { 0 }
	}
	if (a.kind == .j_int || a.kind == .j_float) && (b.kind == .j_int || b.kind == .j_float) {
		af := if a.kind == .j_int { f64(a.i) } else { a.f }
		bf := if b.kind == .j_int { f64(b.i) } else { b.f }
		return if af < bf { -1 } else if af > bf { 1 } else { 0 }
	}
	sa := a.to_str()
	sb := b.to_str()
	return if sa < sb { -1 } else if sa > sb { 1 } else { 0 }
}

// ===== Template Tokenizer (Text / Expr / Stmt / Comment) =====

enum JTplTokKind {
	text
	expr
	stmt
}

struct JTplTok {
	kind JTplTokKind
	body string
}

fn tokenize_jinja_template(src string) ![]JTplTok {
	mut toks := []JTplTok{}
	mut pos := 0
	mut strip_next_leading_ws := false
	for pos < src.len {
		// Find next `{{`, `{%`, or `{#`
		mut next_i := src.len
		mut open_kind := u8(0)
		for i := pos; i + 1 < src.len; i++ {
			if src[i] == `{` && (src[i + 1] == `{` || src[i + 1] == `%` || src[i + 1] == `#`) {
				next_i = i
				open_kind = src[i + 1]
				break
			}
		}
		if next_i > pos {
			mut txt := src[pos..next_i]
			if strip_next_leading_ws {
				txt = txt.trim_left(' \t\r\n')
				strip_next_leading_ws = false
			}
			if txt.len > 0 {
				toks << JTplTok{
					kind: .text
					body: txt
				}
			}
		} else if strip_next_leading_ws {
			strip_next_leading_ws = false
		}
		if next_i >= src.len {
			break
		}
		close_seq := match open_kind {
			`{` { '}}' }
			`%` { '%}' }
			else { '#}' }
		}
		mut body_start := next_i + 2
		mut trim_prev := false
		if body_start < src.len && src[body_start] == `-` {
			trim_prev = true
			body_start++
		}
		if trim_prev && toks.len > 0 && toks[toks.len - 1].kind == .text {
			toks[toks.len - 1] = JTplTok{
				kind: .text
				body: toks[toks.len - 1].body.trim_right(' \t\r\n')
			}
		}
		// Find matching close_seq (respecting quoted strings inside {{ }} and {% %})
		mut close_i := -1
		if open_kind == `#` {
			close_i = src.index_after(close_seq, body_start) or { -1 }
		} else {
			mut in_q := u8(0)
			mut esc := false
			for j := body_start; j + 1 < src.len; j++ {
				ch := src[j]
				if in_q != 0 {
					if esc {
						esc = false
					} else if ch == `\\` {
						esc = true
					} else if ch == in_q {
						in_q = 0
					}
					continue
				}
				if ch == `"` || ch == `'` {
					in_q = ch
					continue
				}
				if ch == close_seq[0] && src[j + 1] == close_seq[1] {
					close_i = j
					break
				}
			}
		}
		if close_i < 0 {
			return error('jinja2: unclosed tag starting at byte ${next_i}')
		}
		mut body_end := close_i
		if body_end > body_start && src[body_end - 1] == `-` {
			strip_next_leading_ws = true
			body_end--
		}
		body := src[body_start..body_end].trim_space()
		if open_kind == `{` {
			toks << JTplTok{
				kind: .expr
				body: body
			}
		} else if open_kind == `%` {
			toks << JTplTok{
				kind: .stmt
				body: body
			}
		}
		pos = close_i + 2
	}
	return toks
}

// ===== Expression Lexer & Recursive Descent Evaluator =====

enum JExpTokKind {
	eof
	ident
	str_lit
	int_lit
	float_lit
	lparen
	rparen
	lbrack
	rbrack
	lbrace
	rbrace
	dot
	comma
	colon
	pipe
	tilde
	plus
	minus
	star
	slash
	percent
	eq
	neq
	lt
	lte
	gt
	gte
	assign
}

struct JExpTok {
	kind JExpTokKind
	val  string
}

fn lex_jinja_expr(src string) ![]JExpTok {
	mut out := []JExpTok{}
	mut i := 0
	for i < src.len {
		ch := src[i]
		if ch == ` ` || ch == `\t` || ch == `\n` || ch == `\r` {
			i++
			continue
		}
		if ch == `"` || ch == `'` {
			q := ch
			i++
			mut sb := strings.new_builder(16)
			mut closed := false
			for i < src.len {
				c := src[i]
				if c == `\\` && i + 1 < src.len {
					i++
					esc := src[i]
					match esc {
						`n` { sb.write_u8(`\n`) }
						`r` { sb.write_u8(`\r`) }
						`t` { sb.write_u8(`\t`) }
						`\\` { sb.write_u8(`\\`) }
						`"` { sb.write_u8(`"`) }
						`'` { sb.write_u8(`'`) }
						else { sb.write_u8(esc) }
					}
					i++
					continue
				}
				if c == q {
					i++
					closed = true
					break
				}
				sb.write_u8(c)
				i++
			}
			if !closed {
				return error('jinja2: unterminated string literal')
			}
			out << JExpTok{
				kind: .str_lit
				val:  sb.str()
			}
			continue
		}
		if ch >= `0` && ch <= `9` {
			start := i
			mut is_flt := false
			for i < src.len && src[i] >= `0` && src[i] <= `9` {
				i++
			}
			if i + 1 < src.len && src[i] == `.` && src[i + 1] >= `0` && src[i + 1] <= `9` {
				is_flt = true
				i++
				for i < src.len && src[i] >= `0` && src[i] <= `9` {
					i++
				}
			}
			out << JExpTok{
				kind: if is_flt { JExpTokKind.float_lit } else { JExpTokKind.int_lit }
				val:  src[start..i]
			}
			continue
		}
		if (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || ch == `_` {
			start := i
			for i < src.len
				&& ((src[i] >= `a` && src[i] <= `z`) || (src[i] >= `A` && src[i] <= `Z`)
				|| (src[i] >= `0` && src[i] <= `9`) || src[i] == `_`) {
				i++
			}
			out << JExpTok{
				kind: .ident
				val:  src[start..i]
			}
			continue
		}
		if i + 1 < src.len {
			two := src[i..i + 2]
			if two == '==' {
				out << JExpTok{
					kind: .eq
					val:  two
				}
				i += 2
				continue
			} else if two == '!=' {
				out << JExpTok{
					kind: .neq
					val:  two
				}
				i += 2
				continue
			} else if two == '<=' {
				out << JExpTok{
					kind: .lte
					val:  two
				}
				i += 2
				continue
			} else if two == '>=' {
				out << JExpTok{
					kind: .gte
					val:  two
				}
				i += 2
				continue
			}
		}
		kind := match ch {
			`(` { JExpTokKind.lparen }
			`)` { JExpTokKind.rparen }
			`[` { JExpTokKind.lbrack }
			`]` { JExpTokKind.rbrack }
			`{` { JExpTokKind.lbrace }
			`}` { JExpTokKind.rbrace }
			`.` { JExpTokKind.dot }
			`,` { JExpTokKind.comma }
			`:` { JExpTokKind.colon }
			`|` { JExpTokKind.pipe }
			`~` { JExpTokKind.tilde }
			`+` { JExpTokKind.plus }
			`-` { JExpTokKind.minus }
			`*` { JExpTokKind.star }
			`/` { JExpTokKind.slash }
			`%` { JExpTokKind.percent }
			`<` { JExpTokKind.lt }
			`>` { JExpTokKind.gt }
			`=` { JExpTokKind.assign }
			else { return error('jinja2: unexpected char `${ch.ascii_str()}` in expression') }
		}
		out << JExpTok{
			kind: kind
			val:  ch.ascii_str()
		}
		i++
	}
	out << JExpTok{
		kind: .eof
	}
	return out
}

struct JMacro {
	name      string
	params    []string
	body_toks []JTplTok
}

const max_jinja_macros = 128

struct JinjaEnv {
mut:
	scopes []map[string]JVal
	macros map[string]JMacro
	depth  int
	iters  int
}

fn new_jinja_env() JinjaEnv {
	return JinjaEnv{
		scopes: [map[string]JVal{}]
		macros: map[string]JMacro{}
	}
}

fn (mut e JinjaEnv) push_scope() {
	e.scopes << map[string]JVal{}
}

fn (mut e JinjaEnv) pop_scope() {
	if e.scopes.len > 1 {
		e.scopes.delete_last()
	}
}

fn (e &JinjaEnv) get(name string) JVal {
	for i := e.scopes.len - 1; i >= 0; i-- {
		if v := e.scopes[i][name] {
			return v
		}
	}
	return j_undef()
}

fn (mut e JinjaEnv) set_local(name string, v &JVal) {
	e.scopes[e.scopes.len - 1][name] = *v
}

fn (mut e JinjaEnv) set_local_str(name string, s string) {
	jv := j_str(s)
	e.set_local(name, &jv)
}

fn (mut e JinjaEnv) set_local_bool(name string, b bool) {
	jv := j_bool(b)
	e.set_local(name, &jv)
}

fn (mut e JinjaEnv) set_namespace_attr(ns_name string, attr string, v &JVal) {
	for i := e.scopes.len - 1; i >= 0; i-- {
		if mut cur := e.scopes[i][ns_name] {
			if cur.kind == .j_dict {
				cur.dict_set(attr, v)
				e.scopes[i][ns_name] = cur
				return
			}
		}
	}
}
