module cognition

import json2
import strings
import tokenizer

pub const jinja_max_loop_iters = 65536
pub const jinja_max_recursion = 64

pub struct JinjaChatRenderOptions {
pub:
	add_generation_prompt bool = true
	enable_thinking       bool = true
	pure_content          bool
	bos_token             string
	eos_token             string
	tools                 []tokenizer.ChatTool
}

pub struct JinjaRenderResult {
pub:
	text             string
	generation_spans [][]int
}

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

fn (mut v JVal) dict_set(k string, val JVal) {
	if k !in v.dict {
		v.dict_keys << k
	}
	v.dict[k] = val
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
			return json_quote_str(v.s)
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
				sb.write_string(json_quote_str(k))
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
				d.dict_set(k, jval_from_json_any(a[k] or { json2.null }))
			}
			return d
		}
		else {
			return j_str(a.str())
		}
	}
}

fn jval_eq(a JVal, b JVal) bool {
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

fn jval_cmp(a JVal, b JVal) int {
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

fn (mut e JinjaEnv) set_local(name string, v JVal) {
	e.scopes[e.scopes.len - 1][name] = v
}

fn (mut e JinjaEnv) set_namespace_attr(ns_name string, attr string, v JVal) {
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

struct JExprParser {
	toks []JExpTok
mut:
	pos int
	env &JinjaEnv
}

fn (p &JExprParser) peek() JExpTok {
	if p.pos < p.toks.len {
		return p.toks[p.pos]
	}
	return JExpTok{
		kind: .eof
	}
}

fn (p &JExprParser) peek_at(offset int) JExpTok {
	idx := p.pos + offset
	if idx >= 0 && idx < p.toks.len {
		return p.toks[idx]
	}
	return JExpTok{
		kind: .eof
	}
}

fn (mut p JExprParser) next() JExpTok {
	t := p.peek()
	if p.pos < p.toks.len {
		p.pos++
	}
	return t
}

fn (mut p JExprParser) eval_expr() !JVal {
	return p.parse_ternary()
}

fn (mut p JExprParser) parse_ternary() !JVal {
	val := p.parse_or()!
	if p.peek().kind == .ident && p.peek().val == 'if' {
		p.next()
		cond := p.parse_or()!
		mut else_val := j_str('')
		if p.peek().kind == .ident && p.peek().val == 'else' {
			p.next()
			else_val = p.parse_ternary()!
		}
		return if cond.is_truthy() { val } else { else_val }
	}
	return val
}

fn (mut p JExprParser) parse_or() !JVal {
	mut left := p.parse_and()!
	for p.peek().kind == .ident && p.peek().val == 'or' {
		p.next()
		right := p.parse_and()!
		if !left.is_truthy() {
			left = right
		}
	}
	return left
}

fn (mut p JExprParser) parse_and() !JVal {
	mut left := p.parse_not()!
	for p.peek().kind == .ident && p.peek().val == 'and' {
		p.next()
		right := p.parse_not()!
		if left.is_truthy() {
			left = right
		}
	}
	return left
}

fn (mut p JExprParser) parse_not() !JVal {
	if p.peek().kind == .ident && p.peek().val == 'not' {
		p.next()
		v := p.parse_not()!
		return j_bool(!v.is_truthy())
	}
	return p.parse_compare()
}

fn jval_contains(container JVal, item JVal) bool {
	return match container.kind {
		.j_str {
			container.s.contains(item.to_str())
		}
		.j_list {
			for el in container.list {
				if jval_eq(el, item) {
					return true
				}
			}
			false
		}
		.j_dict {
			item.to_str() in container.dict
		}
		else {
			false
		}
	}
}

fn (mut p JExprParser) parse_compare() !JVal {
	mut left := p.parse_concat()!
	for {
		t := p.peek()
		if t.kind == .eq {
			p.next()
			r := p.parse_concat()!
			left = j_bool(jval_eq(left, r))
		} else if t.kind == .neq {
			p.next()
			r := p.parse_concat()!
			left = j_bool(!jval_eq(left, r))
		} else if t.kind == .lt {
			p.next()
			r := p.parse_concat()!
			left = j_bool(jval_cmp(left, r) < 0)
		} else if t.kind == .lte {
			p.next()
			r := p.parse_concat()!
			left = j_bool(jval_cmp(left, r) <= 0)
		} else if t.kind == .gt {
			p.next()
			r := p.parse_concat()!
			left = j_bool(jval_cmp(left, r) > 0)
		} else if t.kind == .gte {
			p.next()
			r := p.parse_concat()!
			left = j_bool(jval_cmp(left, r) >= 0)
		} else if t.kind == .ident && t.val == 'in' {
			p.next()
			r := p.parse_concat()!
			left = j_bool(jval_contains(r, left))
		} else if t.kind == .ident && t.val == 'not' && p.peek_at(1).kind == .ident
			&& p.peek_at(1).val == 'in' {
			p.next()
			p.next()
			r := p.parse_concat()!
			left = j_bool(!jval_contains(r, left))
		} else if t.kind == .ident && t.val == 'is' {
			p.next()
			mut neg := false
			if p.peek().kind == .ident && p.peek().val == 'not' {
				neg = true
				p.next()
			}
			test_name := p.next().val
			mut res := match test_name {
				'defined' { left.kind != .j_undef }
				'undefined' { left.kind == .j_undef }
				'none' { left.kind == .j_none }
				'string' { left.kind == .j_str }
				'mapping' { left.kind == .j_dict }
				'iterable', 'sequence' { left.kind == .j_list || left.kind == .j_dict || left.kind == .j_str }
				'boolean' { left.kind == .j_bool }
				'integer', 'number' { left.kind == .j_int || left.kind == .j_float }
				'true' { left.kind == .j_bool && left.b }
				'false' { left.kind == .j_bool && !left.b }
				else { false }
			}
			if neg {
				res = !res
			}
			left = j_bool(res)
		} else {
			break
		}
	}
	return left
}

fn (mut p JExprParser) parse_concat() !JVal {
	mut left := p.parse_add()!
	for p.peek().kind == .tilde {
		p.next()
		r := p.parse_add()!
		left = j_str(left.to_str() + r.to_str())
	}
	return left
}

fn (mut p JExprParser) parse_add() !JVal {
	mut left := p.parse_mul()!
	for p.peek().kind == .plus || p.peek().kind == .minus {
		op := p.next().kind
		r := p.parse_mul()!
		if op == .plus {
			if left.kind == .j_str || r.kind == .j_str {
				left = j_str(left.to_str() + r.to_str())
			} else if left.kind == .j_list && r.kind == .j_list {
				mut items := left.list.clone()
				items << r.list
				left = j_list(items)
			} else if left.kind == .j_float || r.kind == .j_float {
				af := if left.kind == .j_int { f64(left.i) } else { left.f }
				bf := if r.kind == .j_int { f64(r.i) } else { r.f }
				left = j_float(af + bf)
			} else {
				left = j_int(left.i + r.i)
			}
		} else {
			if left.kind == .j_float || r.kind == .j_float {
				af := if left.kind == .j_int { f64(left.i) } else { left.f }
				bf := if r.kind == .j_int { f64(r.i) } else { r.f }
				left = j_float(af - bf)
			} else {
				left = j_int(left.i - r.i)
			}
		}
	}
	return left
}

fn (mut p JExprParser) parse_mul() !JVal {
	mut left := p.parse_unary()!
	for p.peek().kind == .star || p.peek().kind == .slash || p.peek().kind == .percent {
		op := p.next().kind
		r := p.parse_unary()!
		if op == .star {
			if left.kind == .j_str && r.kind == .j_int {
				left = j_str(left.s.repeat(if r.i > 0 { int(r.i) } else { 0 }))
			} else {
				left = j_int(left.i * r.i)
			}
		} else if op == .slash {
			if r.i != 0 {
				left = j_int(left.i / r.i)
			} else {
				left = j_int(0)
			}
		} else {
			if r.i != 0 {
				left = j_int(left.i % r.i)
			} else {
				left = j_int(0)
			}
		}
	}
	return left
}

fn (mut p JExprParser) parse_unary() !JVal {
	if p.peek().kind == .minus {
		p.next()
		v := p.parse_unary()!
		if v.kind == .j_float {
			return j_float(-v.f)
		}
		return j_int(-v.i)
	}
	if p.peek().kind == .plus {
		p.next()
		return p.parse_unary()
	}
	return p.parse_postfix()
}

fn (mut p JExprParser) parse_call_args() !([]JVal, map[string]JVal) {
	mut pos_args := []JVal{}
	mut kw_args := map[string]JVal{}
	if p.peek().kind != .lparen {
		return pos_args, kw_args
	}
	p.next()
	for p.peek().kind != .rparen && p.peek().kind != .eof {
		if p.peek().kind == .ident && p.peek_at(1).kind == .assign {
			k := p.next().val
			p.next()
			v := p.eval_expr()!
			kw_args[k] = v
		} else {
			pos_args << p.eval_expr()!
		}
		if p.peek().kind == .comma {
			p.next()
		} else {
			break
		}
	}
	if p.peek().kind == .rparen {
		p.next()
	}
	return pos_args, kw_args
}

fn apply_jinja_filter(val JVal, fname string, args []JVal, kw map[string]JVal) JVal {
	match fname {
		'tojson' {
			return j_str(val.to_json())
		}
		'trim', 'strip' {
			if args.len > 0 {
				return j_str(val.to_str().trim(args[0].to_str()))
			}
			return j_str(val.to_str().trim_space())
		}
		'lower' {
			return j_str(val.to_str().to_lower())
		}
		'upper' {
			return j_str(val.to_str().to_upper())
		}
		'length', 'count' {
			return match val.kind {
				.j_str { j_int(val.s.len) }
				.j_list { j_int(val.list.len) }
				.j_dict { j_int(val.dict.len) }
				else { j_int(0) }
			}
		}
		'string' {
			return j_str(val.to_str())
		}
		'int' {
			return match val.kind {
				.j_int { val }
				.j_float { j_int(i64(val.f)) }
				.j_str { j_int(val.s.i64()) }
				.j_bool { j_int(if val.b { 1 } else { 0 }) }
				else { j_int(0) }
			}
		}
		'default', 'd' {
			def_v := if args.len > 0 { args[0] } else { j_str('') }
			check_bool := if b_arg := kw['boolean'] { b_arg.is_truthy() } else { args.len > 1 && args[1].is_truthy() }
			if val.kind == .j_undef || (check_bool && !val.is_truthy()) {
				return def_v
			}
			return val
		}
		'join' {
			sep := if args.len > 0 { args[0].to_str() } else { '' }
			if val.kind == .j_list {
				mut parts := []string{cap: val.list.len}
				for el in val.list {
					parts << el.to_str()
				}
				return j_str(parts.join(sep))
			}
			return j_str(val.to_str())
		}
		'replace' {
			if args.len >= 2 {
				return j_str(val.to_str().replace(args[0].to_str(), args[1].to_str()))
			}
			return val
		}
		'items' {
			if val.kind == .j_dict {
				mut pairs := []JVal{cap: val.dict.len}
				keys := if val.dict_keys.len > 0 { val.dict_keys } else { val.dict.keys() }
				for k in keys {
					pairs << j_list([j_str(k), val.dict[k] or { j_none() }])
				}
				return j_list(pairs)
			}
			return j_list([])
		}
		'keys' {
			if val.kind == .j_dict {
				keys := if val.dict_keys.len > 0 { val.dict_keys } else { val.dict.keys() }
				mut out := []JVal{cap: keys.len}
				for k in keys {
					out << j_str(k)
				}
				return j_list(out)
			}
			return j_list([])
		}
		'values' {
			if val.kind == .j_dict {
				keys := if val.dict_keys.len > 0 { val.dict_keys } else { val.dict.keys() }
				mut out := []JVal{cap: keys.len}
				for k in keys {
					out << val.dict[k] or { j_none() }
				}
				return j_list(out)
			}
			return j_list([])
		}
		'list' {
			if val.kind == .j_list {
				return val
			}
			if val.kind == .j_str {
				mut out := []JVal{cap: val.s.len}
				for i := 0; i < val.s.len; i++ {
					out << j_str(val.s[i..i + 1])
				}
				return j_list(out)
			}
			return j_list([])
		}
		'first' {
			if val.kind == .j_list && val.list.len > 0 {
				return val.list[0]
			}
			return j_undef()
		}
		'last' {
			if val.kind == .j_list && val.list.len > 0 {
				return val.list[val.list.len - 1]
			}
			return j_undef()
		}
		'reverse' {
			if val.kind == .j_list {
				mut out := []JVal{cap: val.list.len}
				for i := val.list.len - 1; i >= 0; i-- {
					out << val.list[i]
				}
				return j_list(out)
			}
			return val
		}
		'selectattr', 'rejectattr' {
			if val.kind != .j_list || args.len == 0 {
				return val
			}
			attr := args[0].to_str()
			keep_on_match := fname == 'selectattr'
			mut out := []JVal{}
			for el in val.list {
				mut av := j_undef()
				if el.kind == .j_dict {
					av = el.dict[attr] or { j_undef() }
				}
				mut matched := av.is_truthy()
				if args.len >= 3 {
					op := args[1].to_str()
					target := args[2]
					if op == 'equalto' || op == 'eq' || op == '==' {
						matched = jval_eq(av, target)
					} else if op == 'ne' || op == '!=' {
						matched = !jval_eq(av, target)
					}
				}
				if matched == keep_on_match {
					out << el
				}
			}
			return j_list(out)
		}
		else {
			return val
		}
	}
}

fn call_jinja_method(obj JVal, method string, args []JVal) JVal {
	if obj.kind == .j_str {
		match method {
			'strip' {
				return if args.len > 0 {
					j_str(obj.s.trim(args[0].to_str()))
				} else {
					j_str(obj.s.trim_space())
				}
			}
			'lstrip' {
				return if args.len > 0 {
					j_str(obj.s.trim_left(args[0].to_str()))
				} else {
					j_str(obj.s.trim_left(' \t\r\n'))
				}
			}
			'rstrip' {
				return if args.len > 0 {
					j_str(obj.s.trim_right(args[0].to_str()))
				} else {
					j_str(obj.s.trim_right(' \t\r\n'))
				}
			}
			'startswith' {
				return j_bool(args.len > 0 && obj.s.starts_with(args[0].to_str()))
			}
			'endswith' {
				return j_bool(args.len > 0 && obj.s.ends_with(args[0].to_str()))
			}
			'lower' {
				return j_str(obj.s.to_lower())
			}
			'upper' {
				return j_str(obj.s.to_upper())
			}
			'replace' {
				if args.len >= 2 {
					return j_str(obj.s.replace(args[0].to_str(), args[1].to_str()))
				}
				return obj
			}
			'split' {
				sep := if args.len > 0 { args[0].to_str() } else { ' ' }
				parts := obj.s.split(sep)
				mut items := []JVal{cap: parts.len}
				for pt in parts {
					items << j_str(pt)
				}
				return j_list(items)
			}
			else {}
		}
	}
	if obj.kind == .j_dict {
		match method {
			'get' {
				if args.len == 0 {
					return j_none()
				}
				k := args[0].to_str()
				if v := obj.dict[k] {
					return v
				}
				return if args.len > 1 { args[1] } else { j_none() }
			}
			'items' {
				return apply_jinja_filter(obj, 'items', [], map[string]JVal{})
			}
			'keys' {
				return apply_jinja_filter(obj, 'keys', [], map[string]JVal{})
			}
			'values' {
				return apply_jinja_filter(obj, 'values', [], map[string]JVal{})
			}
			else {}
		}
	}
	return j_undef()
}

fn (mut p JExprParser) parse_postfix() !JVal {
	mut val := p.parse_primary()!
	for {
		if p.peek().kind == .dot {
			p.next()
			attr := p.next().val
			if p.peek().kind == .lparen {
				args, _ := p.parse_call_args()!
				val = call_jinja_method(val, attr, args)
			} else if val.kind == .j_dict {
				val = val.dict[attr] or { j_undef() }
			} else {
				val = j_undef()
			}
		} else if p.peek().kind == .lbrack {
			p.next()
			mut is_slice := false
			mut start_val := j_none()
			mut end_val := j_none()
			if p.peek().kind == .colon {
				is_slice = true
			} else {
				start_val = p.eval_expr()!
				if p.peek().kind == .colon {
					is_slice = true
				}
			}
			if is_slice {
				p.next() // consume ':'
				if p.peek().kind != .rbrack && p.peek().kind != .eof {
					end_val = p.eval_expr()!
				}
				if p.peek().kind == .rbrack {
					p.next()
				}
				if val.kind == .j_list {
					n := val.list.len
					mut s_idx := if start_val.kind == .j_int { int(start_val.i) } else { 0 }
					mut e_idx := if end_val.kind == .j_int { int(end_val.i) } else { n }
					if s_idx < 0 {
						s_idx += n
					}
					if e_idx < 0 {
						e_idx += n
					}
					if s_idx < 0 {
						s_idx = 0
					}
					if e_idx > n {
						e_idx = n
					}
					if s_idx > e_idx {
						val = j_list([])
					} else {
						val = j_list(val.list[s_idx..e_idx].clone())
					}
				} else if val.kind == .j_str {
					n := val.s.len
					mut s_idx := if start_val.kind == .j_int { int(start_val.i) } else { 0 }
					mut e_idx := if end_val.kind == .j_int { int(end_val.i) } else { n }
					if s_idx < 0 {
						s_idx += n
					}
					if e_idx < 0 {
						e_idx += n
					}
					if s_idx < 0 {
						s_idx = 0
					}
					if e_idx > n {
						e_idx = n
					}
					if s_idx > e_idx {
						val = j_str('')
					} else {
						val = j_str(val.s[s_idx..e_idx])
					}
				}
			} else {
				if p.peek().kind == .rbrack {
					p.next()
				}
				if val.kind == .j_dict {
					val = val.dict[start_val.to_str()] or { j_undef() }
				} else if val.kind == .j_list && start_val.kind == .j_int {
					mut idx := int(start_val.i)
					if idx < 0 {
						idx += val.list.len
					}
					val = if idx >= 0 && idx < val.list.len { val.list[idx] } else { j_undef() }
				} else if val.kind == .j_str && start_val.kind == .j_int {
					mut idx := int(start_val.i)
					if idx < 0 {
						idx += val.s.len
					}
					val = if idx >= 0 && idx < val.s.len {
						j_str(val.s[idx..idx + 1])
					} else {
						j_undef()
					}
				} else {
					val = j_undef()
				}
			}
		} else if p.peek().kind == .pipe {
			p.next()
			fname := p.next().val
			mut fargs := []JVal{}
			mut fkw := map[string]JVal{}
			if p.peek().kind == .lparen {
				fargs, fkw = p.parse_call_args()!
			}
			val = apply_jinja_filter(val, fname, fargs, fkw)
		} else {
			break
		}
	}
	return val
}

fn (mut p JExprParser) parse_primary() !JVal {
	t := p.peek()
	match t.kind {
		.str_lit {
			p.next()
			return j_str(t.val)
		}
		.int_lit {
			p.next()
			return j_int(t.val.i64())
		}
		.float_lit {
			p.next()
			return j_float(t.val.f64())
		}
		.lparen {
			p.next()
			v := p.eval_expr()!
			if p.peek().kind == .rparen {
				p.next()
			}
			return v
		}
		.lbrack {
			p.next()
			mut items := []JVal{}
			for p.peek().kind != .rbrack && p.peek().kind != .eof {
				items << p.eval_expr()!
				if p.peek().kind == .comma {
					p.next()
				} else {
					break
				}
			}
			if p.peek().kind == .rbrack {
				p.next()
			}
			return j_list(items)
		}
		.lbrace {
			p.next()
			mut d := j_dict_empty()
			for p.peek().kind != .rbrace && p.peek().kind != .eof {
				k := p.eval_expr()!
				if p.peek().kind == .colon {
					p.next()
				}
				v := p.eval_expr()!
				d.dict_set(k.to_str(), v)
				if p.peek().kind == .comma {
					p.next()
				} else {
					break
				}
			}
			if p.peek().kind == .rbrace {
				p.next()
			}
			return d
		}
		.ident {
			p.next()
			match t.val {
				'true', 'True' {
					return j_bool(true)
				}
				'false', 'False' {
					return j_bool(false)
				}
				'none', 'None' {
					return j_none()
				}
				else {}
			}
			if p.peek().kind == .lparen {
				pos_args, kw_args := p.parse_call_args()!
				return p.call_builtin_or_macro(t.val, pos_args, kw_args)
			}
			return p.env.get(t.val)
		}
		else {
			return j_undef()
		}
	}
}

fn (mut p JExprParser) call_builtin_or_macro(name string, args []JVal, kw map[string]JVal) !JVal {
	match name {
		'namespace' {
			mut ns := j_dict_empty()
			for k, v in kw {
				ns.dict_set(k, v)
			}
			return ns
		}
		'raise_exception' {
			msg := if args.len > 0 { args[0].to_str() } else { 'template exception' }
			return error('jinja2: ${msg}')
		}
		'len' {
			if args.len == 0 {
				return j_int(0)
			}
			return apply_jinja_filter(args[0], 'length', [], map[string]JVal{})
		}
		'range' {
			mut start := i64(0)
			mut stop := i64(0)
			mut step := i64(1)
			if args.len == 1 {
				stop = args[0].i
			} else if args.len >= 2 {
				start = args[0].i
				stop = args[1].i
				if args.len >= 3 && args[2].i != 0 {
					step = args[2].i
				}
			}
			mut items := []JVal{}
			mut count := 0
			for i := start; (step > 0 && i < stop) || (step < 0 && i > stop); i += step {
				items << j_int(i)
				count++
				if count >= jinja_max_loop_iters {
					break
				}
			}
			return j_list(items)
		}
		else {
			if mac := p.env.macros[name] {
				if p.env.depth >= jinja_max_recursion {
					return error('jinja2: macro recursion limit exceeded')
				}
				p.env.depth++
				p.env.push_scope()
				for idx, pname in mac.params {
					if idx < args.len {
						p.env.set_local(pname, args[idx])
					} else if kv := kw[pname] {
						p.env.set_local(pname, kv)
					} else {
						p.env.set_local(pname, j_undef())
					}
				}
				mut sb := strings.new_builder(64)
				mut spans := [][]int{}
				eval_jinja_tokens(mac.body_toks, 0, mac.body_toks.len, mut p.env, mut sb, mut
					spans)!
				p.env.pop_scope()
				p.env.depth--
				return j_str(sb.str())
			}
			return j_undef()
		}
	}
}

fn eval_jinja_expr_str(expr_src string, mut env JinjaEnv) !JVal {
	toks := lex_jinja_expr(expr_src)!
	mut parser := JExprParser{
		toks: toks
		env:  &env
	}
	return parser.eval_expr()
}

fn find_matching_block_end(toks []JTplTok, start_idx int, open_kw string, close_kw string) !int {
	mut depth := 1
	for i := start_idx; i < toks.len; i++ {
		if toks[i].kind != .stmt {
			continue
		}
		b := toks[i].body
		if b == open_kw || b.starts_with(open_kw + ' ') {
			depth++
		} else if b == close_kw || b.starts_with(close_kw + ' ') {
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return error('jinja2: missing `${close_kw}` for `${open_kw}`')
}

fn eval_jinja_tokens(toks []JTplTok, start int, end int, mut env JinjaEnv, mut out strings.Builder, mut gen_spans [][]int) ! {
	mut i := start
	for i < end {
		tok := toks[i]
		if tok.kind == .text {
			out.write_string(tok.body)
			i++
			continue
		}
		if tok.kind == .expr {
			v := eval_jinja_expr_str(tok.body, mut env)!
			out.write_string(v.to_str())
			i++
			continue
		}
		// Statement handling
		body := tok.body
		if body.starts_with('set ') {
			rest := body[4..].trim_space()
			if eq_idx := rest.index('=') {
				lhs := rest[..eq_idx].trim_space()
				rhs := rest[eq_idx + 1..].trim_space()
				val := eval_jinja_expr_str(rhs, mut env)!
				if dot_idx := lhs.index('.') {
					ns_name := lhs[..dot_idx].trim_space()
					attr := lhs[dot_idx + 1..].trim_space()
					env.set_namespace_attr(ns_name, attr, val)
				} else {
					env.set_local(lhs, val)
				}
			}
			i++
			continue
		}
		if body.starts_with('if ') {
			end_if := find_matching_block_end(toks, i + 1, 'if', 'endif')!
			// Split top-level branches (if / elif / else)
			mut branch_conds := []string{}
			mut branch_starts := []int{}
			mut branch_ends := []int{}
			branch_conds << body[3..].trim_space()
			branch_starts << i + 1
			mut depth := 0
			for j := i + 1; j < end_if; j++ {
				if toks[j].kind != .stmt {
					continue
				}
				sb := toks[j].body
				if sb.starts_with('if ') {
					depth++
				} else if sb == 'endif' {
					depth--
				} else if depth == 0 && (sb.starts_with('elif ') || sb == 'else') {
					branch_ends << j
					if sb.starts_with('elif ') {
						branch_conds << sb[5..].trim_space()
					} else {
						branch_conds << ''
					}
					branch_starts << j + 1
				}
			}
			branch_ends << end_if
			for bi := 0; bi < branch_conds.len; bi++ {
				cond_s := branch_conds[bi]
				mut take := false
				if cond_s.len == 0 {
					take = true
				} else {
					cv := eval_jinja_expr_str(cond_s, mut env)!
					take = cv.is_truthy()
				}
				if take {
					eval_jinja_tokens(toks, branch_starts[bi], branch_ends[bi], mut env, mut
						out, mut gen_spans)!
					break
				}
			}
			i = end_if + 1
			continue
		}
		if body.starts_with('for ') {
			end_for := find_matching_block_end(toks, i + 1, 'for', 'endfor')!
			rest := body[4..].trim_space()
			in_idx := rest.index(' in ') or {
				return error('jinja2: malformed for loop `${body}`')
			}
			vars_part := rest[..in_idx].trim_space()
			iter_expr := rest[in_idx + 4..].trim_space()
			iter_val := eval_jinja_expr_str(iter_expr, mut env)!
			mut items := []JVal{}
			if iter_val.kind == .j_list {
				items = iter_val.list
			} else if iter_val.kind == .j_dict {
				keys := if iter_val.dict_keys.len > 0 {
					iter_val.dict_keys
				} else {
					iter_val.dict.keys()
				}
				for k in keys {
					items << j_str(k)
				}
			}
			var_names := vars_part.split(',').map(it.trim_space())
			env.push_scope()
			n := items.len
			for idx, item in items {
				env.iters++
				if env.iters > jinja_max_loop_iters {
					env.pop_scope()
					return error('jinja2: max loop iteration limit exceeded')
				}
				if var_names.len == 2 && item.kind == .j_list && item.list.len >= 2 {
					env.set_local(var_names[0], item.list[0])
					env.set_local(var_names[1], item.list[1])
				} else if var_names.len >= 1 {
					env.set_local(var_names[0], item)
				}
				mut loop_obj := j_dict_empty()
				loop_obj.dict_set('index', j_int(idx + 1))
				loop_obj.dict_set('index0', j_int(idx))
				loop_obj.dict_set('first', j_bool(idx == 0))
				loop_obj.dict_set('last', j_bool(idx == n - 1))
				loop_obj.dict_set('length', j_int(n))
				loop_obj.dict_set('revindex', j_int(n - idx))
				loop_obj.dict_set('revindex0', j_int(n - idx - 1))
				env.set_local('loop', loop_obj)
				eval_jinja_tokens(toks, i + 1, end_for, mut env, mut out, mut gen_spans)!
			}
			env.pop_scope()
			i = end_for + 1
			continue
		}
		if body.starts_with('macro ') {
			end_mac := find_matching_block_end(toks, i + 1, 'macro', 'endmacro')!
			sig := body[6..].trim_space()
			lp := sig.index('(') or { return error('jinja2: malformed macro `${body}`') }
			rp := sig.last_index(')') or { return error('jinja2: malformed macro `${body}`') }
			mname := sig[..lp].trim_space()
			raw_params := sig[lp + 1..rp].trim_space()
			mut params := []string{}
			if raw_params.len > 0 {
				for rp_item in raw_params.split(',') {
					p_clean := rp_item.split('=')[0].trim_space()
					if p_clean.len > 0 {
						params << p_clean
					}
				}
			}
			env.macros[mname] = JMacro{
				name:      mname
				params:    params
				body_toks: toks[i + 1..end_mac].clone()
			}
			i = end_mac + 1
			continue
		}
		if body == 'generation' {
			end_gen := find_matching_block_end(toks, i + 1, 'generation', 'endgeneration')!
			span_start := out.len
			eval_jinja_tokens(toks, i + 1, end_gen, mut env, mut out, mut gen_spans)!
			span_end := out.len
			gen_spans << [span_start, span_end]
			i = end_gen + 1
			continue
		}
		i++
	}
}

fn build_chat_jinja_env(messages []tokenizer.ChatMessage, opts JinjaChatRenderOptions) JinjaEnv {
	mut env := new_jinja_env()
	mut msg_vals := []JVal{cap: messages.len}
	for m in messages {
		mut md := j_dict_empty()
		md.dict_set('role', j_str(m.role))
		md.dict_set('content', j_str(m.content))
		if m.reasoning_content.len > 0 {
			md.dict_set('reasoning_content', j_str(m.reasoning_content))
		}
		if m.name.len > 0 {
			md.dict_set('name', j_str(m.name))
		}
		if m.tool_call_id.len > 0 {
			md.dict_set('tool_call_id', j_str(m.tool_call_id))
		}
		if m.tool_calls.len > 0 {
			mut tcs := []JVal{cap: m.tool_calls.len}
			for tc in m.tool_calls {
				mut tcd := j_dict_empty()
				tcd.dict_set('id', j_str(tc.id))
				tcd.dict_set('type', j_str(if tc.call_type.len > 0 { tc.call_type } else { 'function' }))
				mut fnd := j_dict_empty()
				fnd.dict_set('name', j_str(tc.name))
				if decoded := json2.decode[json2.Any](tc.arguments) {
					fnd.dict_set('arguments', jval_from_json_any(decoded))
				} else {
					fnd.dict_set('arguments', j_str(tc.arguments))
				}
				tcd.dict_set('function', fnd)
				tcs << tcd
			}
			md.dict_set('tool_calls', j_list(tcs))
		}
		msg_vals << md
	}
	env.set_local('messages', j_list(msg_vals))
	env.set_local('add_generation_prompt', j_bool(opts.add_generation_prompt))
	env.set_local('enable_thinking', j_bool(opts.enable_thinking && !opts.pure_content))
	env.set_local('pure_content', j_bool(opts.pure_content))
	env.set_local('bos_token', j_str(opts.bos_token))
	env.set_local('eos_token', j_str(opts.eos_token))
	if opts.tools.len > 0 {
		mut tvals := []JVal{cap: opts.tools.len}
		for t in opts.tools {
			mut td := j_dict_empty()
			td.dict_set('type', j_str(if t.tool_type.len > 0 { t.tool_type } else { 'function' }))
			mut fd := j_dict_empty()
			fd.dict_set('name', j_str(t.function.name))
			fd.dict_set('description', j_str(t.function.description))
			if decoded := json2.decode[json2.Any](t.function.parameters) {
				fd.dict_set('parameters', jval_from_json_any(decoded))
			} else {
				fd.dict_set('parameters', j_dict_empty())
			}
			td.dict_set('function', fd)
			tvals << td
		}
		env.set_local('tools', j_list(tvals))
	}
	return env
}

// Enforce `pure_content` mode: if a rendered chat prompt ends with an unclosed `<think>`
// opener (e.g. `<think>\n`), immediately close it (`\n</think>\n\n`) so the model emits
// pure final answer content directly without a reasoning preamble.
pub fn apply_pure_content_closing(rendered string) string {
	last_open := rendered.last_index('<think>') or { return rendered }
	last_close := rendered.last_index('</think>') or { -1 }
	if last_open > last_close {
		if rendered.ends_with('\n') {
			return rendered + '\n</think>\n\n'
		}
		return rendered + '\n\n</think>\n\n'
	}
	return rendered
}

// Render a Jinja2 chat template with full AST evaluation and `{% generation %}` span tracking.
pub fn render_chat_template_with_spans(template_src string, messages []tokenizer.ChatMessage, opts JinjaChatRenderOptions) !JinjaRenderResult {
	toks := tokenize_jinja_template(template_src)!
	mut env := build_chat_jinja_env(messages, opts)
	mut sb := strings.new_builder(template_src.len + messages.len * 64)
	mut spans := [][]int{}
	eval_jinja_tokens(toks, 0, toks.len, mut env, mut sb, mut spans)!
	mut text := sb.str()
	if opts.pure_content {
		text = apply_pure_content_closing(text)
	}
	return JinjaRenderResult{
		text:             text
		generation_spans: spans
	}
}

// Render a Jinja2 chat template to a string (supporting `pure_content` mode).
pub fn render_chat_template(template_src string, messages []tokenizer.ChatMessage, opts JinjaChatRenderOptions) !string {
	res := render_chat_template_with_spans(template_src, messages, opts)!
	return res.text
}
