module cognition

import json2
import strings

// ============================================================================
// Multi-Family Tool & Reasoning Wire Dialect Translators
// Supports: Qwen, DSML, ERNIE, HY4, Atem/Gemma, pipe_tool, Ling32, XTML+sideband,
//           Muse, MiMo, Mistral, xml_attr, argkey, channel_json, pythonic
// ============================================================================

pub enum WireDialect {
	auto_detect
	qwen
	dsml
	ernie
	hy4
	atem_gemma
	pipe_tool
	ling32
	xtml
	muse
	mimo
	mistral
	xml_attr
	argkey
	channel_json
	pythonic
}

pub struct WireTranslationResult {
pub:
	dialect          WireDialect
	canonical_text   string
	sideband         []string
	translated_calls int
}

pub fn parse_wire_dialect(name string) WireDialect {
	match name.trim_space().to_lower() {
		'qwen', 'qwen3', 'qwen4' { return .qwen }
		'dsml', 'deepseek', 'deepseek_v4' { return .dsml }
		'ernie' { return .ernie }
		'hy4', 'hunyuan', 'hy4f' { return .hy4 }
		'atem', 'gemma', 'atem_gemma', 'gemma4' { return .atem_gemma }
		'pipe_tool', 'reasoning_tag' { return .pipe_tool }
		'ling32', 'ling' { return .ling32 }
		'xtml' { return .xtml }
		'muse' { return .muse }
		'mimo' { return .mimo }
		'mistral' { return .mistral }
		'xml_attr' { return .xml_attr }
		'argkey' { return .argkey }
		'channel_json', 'harmony' { return .channel_json }
		'pythonic', 'llama_pythonic' { return .pythonic }
		else { return .auto_detect }
	}
}

pub fn detect_wire_dialect(raw string) WireDialect {
	if raw.contains('DSML｜') || raw.contains('<｜DSML｜') {
		return .dsml
	}
	if raw.contains('<|channel|>') && raw.contains('<|message|>') {
		return .channel_json
	}
	if raw.contains('<xtml:call') || raw.contains('<xtml:think>') || raw.contains('<xtml:sideband>') {
		return .xtml
	}
	if raw.contains('[TOOL_CALLS]') || raw.contains('[THINK]') {
		return .mistral
	}
	if raw.contains('<|thought|>') || raw.contains('<|tool_call>') || raw.contains('<tool_call|>')
		|| raw.contains('<|"|>') || has_gemma_call_opener(raw) {
		return .atem_gemma
	}
	if raw.contains('<|tool_call|>') || raw.contains('<reasoning>') {
		return .pipe_tool
	}
	if raw.contains('<|call|>') || raw.contains('<|think|>') {
		return .ling32
	}
	if raw.contains('<muse_tool') || raw.contains('<muse_think>') {
		return .muse
	}
	if raw.contains('<mimo_call>') || raw.contains('<mimo_think>') {
		return .mimo
	}
	if raw.contains('<thought>') {
		return .ernie
	}
	if raw.contains('<invoke name=') {
		return .hy4
	}
	if raw.contains('<arg key=') {
		return .argkey
	}
	if raw.contains('<call name=') {
		return .xml_attr
	}
	tr := raw.trim_space()
	if tr.starts_with('[') && tr.ends_with(']') && tr.contains('(') && tr.contains(')') {
		return .pythonic
	}
	return .qwen
}

fn wire_json_escape(s string) string {
	mut sb := strings.new_builder(s.len + 4)
	sb.write_u8(`"`)
	for ch in s {
		match ch {
			`"` { sb.write_string('\\"') }
			`\\` { sb.write_string('\\\\') }
			`\n` { sb.write_string('\\n') }
			`\r` { sb.write_string('\\r') }
			`\t` { sb.write_string('\\t') }
			else { sb.write_u8(ch) }
		}
	}
	sb.write_u8(`"`)
	return sb.str()
}

fn wire_build_tool_call_tag(name string, args_json string) string {
	norm_args := if args_json.trim_space().len > 0 { args_json.trim_space() } else { '{}' }
	return '<tool_call>{"name":${wire_json_escape(name.trim_space())},"arguments":${norm_args}}</tool_call>'
}

fn wire_map_to_json(m map[string]string) string {
	mut keys := m.keys()
	keys.sort()
	mut sb := strings.new_builder(64)
	sb.write_u8(`{`)
	for i, k in keys {
		if i > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string(wire_json_escape(k))
		sb.write_u8(`:`)
		val := m[k].trim_space()
		if val == 'true' || val == 'false' || val == 'null'
			|| (val.starts_with('{') && val.ends_with('}'))
			|| (val.starts_with('[') && val.ends_with(']')) || wire_is_number(val) {
			sb.write_string(val)
		} else {
			sb.write_string(wire_json_escape(val))
		}
	}
	sb.write_u8(`}`)
	return sb.str()
}

fn wire_is_number(s string) bool {
	if s.len == 0 {
		return false
	}
	mut has_digit := false
	mut has_dot := false
	for i, ch in s {
		if ch == `-` && i == 0 {
			continue
		}
		if ch == `.` && !has_dot {
			has_dot = true
			continue
		}
		if ch >= `0` && ch <= `9` {
			has_digit = true
			continue
		}
		return false
	}
	return has_digit
}

fn extract_attr_value(tag string, attr string) string {
	pat_dq := '${attr}="'
	if idx := tag.index(pat_dq) {
		rest := tag[idx + pat_dq.len..]
		if end := rest.index('"') {
			return rest[..end]
		}
	}
	pat_sq := "${attr}='"
	if idx := tag.index(pat_sq) {
		rest := tag[idx + pat_sq.len..]
		if end := rest.index("'") {
			return rest[..end]
		}
	}
	return ''
}

fn translate_dsml(raw string) (string, int) {
	mut out := raw
	mut calls := 0
	for {
		inv_start := out.index('<｜DSML｜invoke') or { break }
		tag_end := out.index_after('>', inv_start) or { break }
		close_tag := '</｜DSML｜invoke>'
		inv_end := out.index_after(close_tag, tag_end + 1) or { break }
		header := out[inv_start..tag_end + 1]
		body := out[tag_end + 1..inv_end]
		name := extract_attr_value(header, 'name')
		mut params := map[string]string{}
		mut ppos := 0
		for {
			ps := body.index_after('<｜DSML｜parameter', ppos) or { break }
			pe := body.index_after('>', ps) or { break }
			pc := body.index_after('</｜DSML｜parameter>', pe + 1) or { break }
			pname := extract_attr_value(body[ps..pe + 1], 'name')
			pval := body[pe + 1..pc].trim_space()
			if pname.len > 0 {
				params[pname] = pval
			}
			ppos = pc + '</｜DSML｜parameter>'.len
		}
		repl := wire_build_tool_call_tag(name, wire_map_to_json(params))
		out = out[..inv_start] + repl + out[inv_end + close_tag.len..]
		calls++
	}
	out = out.replace('<｜DSML｜function_calls>', '').replace('</｜DSML｜function_calls>', '')
	return out, calls
}

fn replace_mistral_think_tags(s string) string {
	return s.replace('[THINK]', '<think>').replace('[/THINK]', '</think>')
}

fn translate_mistral(raw string) (string, int) {
	if !raw.contains('[TOOL_CALLS]') {
		return replace_mistral_think_tags(raw), 0
	}
	mut sb := strings.new_builder(raw.len + 64)
	mut calls := 0
	mut pos := 0
	for pos < raw.len {
		idx := raw.index_after('[TOOL_CALLS]', pos) or {
			sb.write_string(replace_mistral_think_tags(raw[pos..]))
			break
		}
		sb.write_string(replace_mistral_think_tags(raw[pos..idx]))
		after_tag := idx + '[TOOL_CALLS]'.len
		mut ws_end := after_tag
		for ws_end < raw.len && raw[ws_end] in [` `, `\t`, `\r`, `\n`] {
			ws_end++
		}
		if ws_end < raw.len && raw[ws_end] == `[` {
			arr_end, ok := skip_json_value_end(raw, ws_end, raw.len)
			if ok {
				if decoded := json2.decode[json2.Any](raw[ws_end..arr_end]) {
					if decoded is []json2.Any {
						for item in decoded {
							m := item.as_map()
							name := (m['name'] or { json2.Any('') }).str()
							args_any := m['arguments'] or { json2.Any(map[string]json2.Any{}) }
							args_str := if args_any is string { args_any } else { args_any.json_str() }
							if name.len > 0 {
								sb.write_string(wire_build_tool_call_tag(name, args_str))
								calls++
							}
						}
						pos = arr_end
						continue
					}
				}
				// Malformed legacy array: drop the raw marker payload, never leak it.
				pos = arr_end
				continue
			}
			// Unclosed/invalid bracket after the marker: fail closed and drop the remainder.
			break
		}
		args_idx := raw.index_after('[ARGS]', ws_end) or {
			// Malformed header without [ARGS]: suppress until the next marker (or EOF).
			if next_tc := raw.index_after('[TOOL_CALLS]', after_tag) {
				pos = next_tc
				continue
			}
			break
		}
		next_tc := raw.index_after('[TOOL_CALLS]', ws_end) or { -1 }
		if next_tc >= 0 && next_tc < args_idx {
			// Malformed header before the next marker: resync on that marker.
			pos = next_tc
			continue
		}
		name := extract_mistral_v15_name(raw[ws_end..args_idx])
		if !is_valid_mistral_v15_tool_name(name) {
			if nb := raw.index_after('[TOOL_CALLS]', args_idx + '[ARGS]'.len) {
				pos = nb
				continue
			}
			break
		}
		mut json_start := args_idx + '[ARGS]'.len
		for json_start < raw.len && raw[json_start] in [` `, `\t`, `\r`, `\n`] {
			json_start++
		}
		if json_start < raw.len && raw[json_start] == `{` {
			json_end, ok := skip_json_value_end(raw, json_start, raw.len)
			if ok {
				sb.write_string(wire_build_tool_call_tag(name, raw[json_start..json_end]))
				calls++
				pos = json_end
				continue
			}
			// Unclosed JSON args: keep canonical text for parser-level fail-closed suppression.
			sb.write_string(raw[idx..])
			break
		}
		// Non-JSON args payload: suppress and resync on the next marker.
		if nb := raw.index_after('[TOOL_CALLS]', args_idx + '[ARGS]'.len) {
			pos = nb
			continue
		}
		break
	}
	return sb.str(), calls
}

fn has_gemma_call_opener(raw string) bool {
	mut pos := 0
	for {
		idx := raw.index_after('call:', pos) or { return false }
		brace := raw.index_after('{', idx + 5) or { return false }
		name := raw[idx + 5..brace].trim_space()
		if name.len > 0 && !name.contains(' ') && !name.contains('\n') && !name.contains('<') {
			return true
		}
		pos = idx + 5
	}
	return false
}

struct GemmaParser {
	src string
mut:
	pos int
}

fn (mut p GemmaParser) skip_ws() {
	for p.pos < p.src.len {
		ch := p.src[p.pos]
		if ch == ` ` || ch == `\t` || ch == `\n` || ch == `\r` {
			p.pos++
		} else {
			break
		}
	}
}

fn (p &GemmaParser) at_wrapper_end() bool {
	return p.pos < p.src.len && p.src[p.pos..].starts_with('<tool_call|>')
}

fn (mut p GemmaParser) parse_string() string {
	if p.src[p.pos..].starts_with('<|"|>') {
		p.pos += 5
		start := p.pos
		if end := p.src.index_after('<|"|>', start) {
			p.pos = end + 5
			return p.src[start..end]
		}
		// Unclosed EOF recovery: stop before `<tool_call|>` if present.
		if wend := p.src.index_after('<tool_call|>', start) {
			p.pos = wend
			return p.src[start..wend]
		}
		p.pos = p.src.len
		return p.src[start..]
	}
	quote := p.src[p.pos]
	p.pos++
	mut sb := strings.new_builder(32)
	for p.pos < p.src.len {
		ch := p.src[p.pos]
		if ch == `\\` && p.pos + 1 < p.src.len {
			nxt := p.src[p.pos + 1]
			match nxt {
				`n` { sb.write_u8(`\n`) }
				`r` { sb.write_u8(`\r`) }
				`t` { sb.write_u8(`\t`) }
				else { sb.write_u8(nxt) }
			}
			p.pos += 2
			continue
		}
		if ch == quote {
			p.pos++
			break
		}
		sb.write_u8(ch)
		p.pos++
	}
	return sb.str()
}

fn (mut p GemmaParser) parse_key() string {
	p.skip_ws()
	if p.pos >= p.src.len || p.at_wrapper_end() {
		return ''
	}
	if p.src[p.pos..].starts_with('<|"|>') || p.src[p.pos] == `"` || p.src[p.pos] == `'` {
		return p.parse_string()
	}
	start := p.pos
	for p.pos < p.src.len && !p.at_wrapper_end() {
		ch := p.src[p.pos]
		if ch == `:` || ch == `,` || ch == `}` || ch == `]` || ch == ` ` || ch == `\t`
			|| ch == `\n` || ch == `\r` {
			break
		}
		p.pos++
	}
	return p.src[start..p.pos].trim_space()
}

fn (mut p GemmaParser) parse_value() string {
	p.skip_ws()
	if p.pos >= p.src.len || p.at_wrapper_end() {
		return 'null'
	}
	if p.src[p.pos..].starts_with('<|"|>') || p.src[p.pos] == `"` || p.src[p.pos] == `'` {
		return wire_json_escape(p.parse_string())
	}
	if p.src[p.pos] == `{` {
		return p.parse_object()
	}
	if p.src[p.pos] == `[` {
		return p.parse_array()
	}
	start := p.pos
	for p.pos < p.src.len && !p.at_wrapper_end() {
		ch := p.src[p.pos]
		if ch == `,` || ch == `}` || ch == `]` || ch == `\n` || ch == `\r` {
			break
		}
		p.pos++
	}
	tok := p.src[start..p.pos].trim_space()
	if tok.len == 0 {
		return 'null'
	}
	if tok == 'true' || tok == 'false' || tok == 'null' || wire_is_number(tok) {
		return tok
	}
	return wire_json_escape(tok)
}

fn (mut p GemmaParser) parse_object() string {
	if p.pos < p.src.len && p.src[p.pos] == `{` {
		p.pos++
	}
	mut sb := strings.new_builder(64)
	sb.write_u8(`{`)
	mut count := 0
	for p.pos < p.src.len {
		p.skip_ws()
		if p.pos >= p.src.len || p.at_wrapper_end() {
			break
		}
		if p.src[p.pos] == `}` {
			p.pos++
			break
		}
		if p.src[p.pos] == `,` {
			p.pos++
			continue
		}
		k := p.parse_key()
		p.skip_ws()
		if k.len == 0 {
			if p.pos < p.src.len && !p.at_wrapper_end() {
				p.pos++
			}
			continue
		}
		mut v_json := 'null'
		if p.pos < p.src.len && p.src[p.pos] == `:` {
			p.pos++
			v_json = p.parse_value()
		}
		if count > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string(wire_json_escape(k))
		sb.write_u8(`:`)
		sb.write_string(v_json)
		count++
	}
	sb.write_u8(`}`)
	return sb.str()
}

fn (mut p GemmaParser) parse_array() string {
	if p.pos < p.src.len && p.src[p.pos] == `[` {
		p.pos++
	}
	mut sb := strings.new_builder(32)
	sb.write_u8(`[`)
	mut count := 0
	for p.pos < p.src.len {
		p.skip_ws()
		if p.pos >= p.src.len || p.at_wrapper_end() {
			break
		}
		if p.src[p.pos] == `]` {
			p.pos++
			break
		}
		if p.src[p.pos] == `,` {
			p.pos++
			continue
		}
		v_json := p.parse_value()
		if count > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string(v_json)
		count++
	}
	sb.write_u8(`]`)
	return sb.str()
}

fn translate_atem_gemma(raw string) (string, int) {
	mut out := raw.replace('<|thought|>', '<think>').replace('<|/thought|>', '</think>')
	mut calls := 0
	mut scan_pos := 0
	for {
		idx := out.index_after('call:', scan_pos) or { break }
		brace := out.index_after('{', idx + 5) or { break }
		name := out[idx + 5..brace].trim_space()
		if name.len == 0 || name.contains(' ') || name.contains('\n') || name.contains('<') {
			scan_pos = idx + 5
			continue
		}
		mut gp := GemmaParser{
			src: out
			pos: brace
		}
		args_json := gp.parse_object()
		end_pos := gp.pos
		repl := wire_build_tool_call_tag(name, args_json)
		out = out[..idx] + repl + out[end_pos..]
		scan_pos = idx + repl.len
		calls++
	}
	out = out.replace('<|tool_call>', '').replace('<tool_call|>', '')
	return out, calls
}

fn translate_xtml(raw string) (string, []string, int) {
	mut out := raw.replace('<xtml:think>', '<think>').replace('</xtml:think>', '</think>')
	mut sideband := []string{}
	mut calls := 0
	for {
		sb_s := out.index('<xtml:sideband>') or { break }
		sb_e := out.index_after('</xtml:sideband>', sb_s + '<xtml:sideband>'.len) or { break }
		sideband << out[sb_s + '<xtml:sideband>'.len..sb_e].trim_space()
		out = out[..sb_s] + out[sb_e + '</xtml:sideband>'.len..]
	}
	for {
		cs := out.index('<xtml:call') or { break }
		te := out.index_after('>', cs) or { break }
		ce := out.index_after('</xtml:call>', te + 1) or { break }
		name := extract_attr_value(out[cs..te + 1], 'name')
		body := out[te + 1..ce].trim_space()
		repl := wire_build_tool_call_tag(name, body)
		out = out[..cs] + repl + out[ce + '</xtml:call>'.len..]
		calls++
	}
	return out, sideband, calls
}

fn translate_xml_attr(raw string) (string, int) {
	mut out := raw
	mut calls := 0
	for {
		cs := out.index('<call ') or { break }
		ce := out.index_after('/>', cs) or { break }
		tag := out[cs + 6..ce].trim_space()
		name := extract_attr_value(tag, 'name')
		mut params := map[string]string{}
		mut i := 0
		for i < tag.len {
			for i < tag.len && (tag[i] == ` ` || tag[i] == `\t` || tag[i] == `\n`) {
				i++
			}
			ks := i
			for i < tag.len && tag[i] != `=` && tag[i] != ` ` {
				i++
			}
			if i >= tag.len || tag[i] != `=` {
				break
			}
			key := tag[ks..i].trim_space()
			i++ // skip =
			if i < tag.len && (tag[i] == `"` || tag[i] == `'`) {
				q := tag[i]
				i++
				vs := i
				for i < tag.len && tag[i] != q {
					i++
				}
				val := tag[vs..i]
				if i < tag.len {
					i++
				}
				if key.len > 0 && key != 'name' {
					params[key] = val
				}
			}
		}
		repl := wire_build_tool_call_tag(name, wire_map_to_json(params))
		out = out[..cs] + repl + out[ce + 2..]
		calls++
	}
	return out, calls
}

fn translate_argkey(raw string) (string, int) {
	mut out := raw
	mut calls := 0
	for {
		ts := out.index('<tool ') or { break }
		te := out.index_after('>', ts) or { break }
		tc := out.index_after('</tool>', te + 1) or { break }
		name := extract_attr_value(out[ts..te + 1], 'name')
		body := out[te + 1..tc]
		mut params := map[string]string{}
		mut p := 0
		for {
			as_ := body.index_after('<arg ', p) or { break }
			ae := body.index_after('>', as_) or { break }
			ac := body.index_after('</arg>', ae + 1) or { break }
			k := extract_attr_value(body[as_..ae + 1], 'key')
			v := body[ae + 1..ac].trim_space()
			if k.len > 0 {
				params[k] = v
			}
			p = ac + '</arg>'.len
		}
		repl := wire_build_tool_call_tag(name, wire_map_to_json(params))
		out = out[..ts] + repl + out[tc + '</tool>'.len..]
		calls++
	}
	return out, calls
}

fn translate_channel_json(raw string) (string, int) {
	mut sb := strings.new_builder(raw.len + 64)
	mut calls := 0
	parts := raw.split('<|channel|>')
	for idx, seg in parts {
		if idx == 0 {
			if seg.len > 0 {
				sb.write_string(seg)
			}
			continue
		}
		msg_i := seg.index('<|message|>') or {
			sb.write_string(seg)
			continue
		}
		hdr := seg[..msg_i].trim_space()
		mut body := seg[msg_i + '<|message|>'.len..]
		body = body.replace('<|end|>', '').replace('<|call|>', '').trim_space()
		if hdr.starts_with('analysis') {
			sb.write_string('<think>${body}</think>')
		} else if hdr.contains('to=functions.') {
			fn_name := hdr.all_after('to=functions.').split_any(' \t\r\n<')[0].trim_space()
			sb.write_string(wire_build_tool_call_tag(fn_name, body))
			calls++
		} else {
			sb.write_string(body)
		}
	}
	return sb.str(), calls
}

fn translate_pythonic(raw string) (string, int) {
	tr := raw.trim_space()
	if !(tr.starts_with('[') && tr.ends_with(']')) {
		return raw, 0
	}
	inner := tr[1..tr.len - 1].trim_space()
	mut sb := strings.new_builder(raw.len + 64)
	mut calls := 0
	mut pos := 0
	for pos < inner.len {
		for pos < inner.len && (inner[pos] == ` ` || inner[pos] == `,` || inner[pos] == `\n`) {
			pos++
		}
		if pos >= inner.len {
			break
		}
		lp := inner.index_after('(', pos) or { break }
		rp := inner.index_after(')', lp + 1) or { break }
		fn_name := inner[pos..lp].trim_space()
		args_raw := inner[lp + 1..rp].trim_space()
		mut params := map[string]string{}
		if args_raw.len > 0 {
			for kv in args_raw.split(',') {
				if eq := kv.index('=') {
					k := kv[..eq].trim_space()
					v := kv[eq + 1..].trim_space().trim('"\'')
					if k.len > 0 {
						params[k] = v
					}
				}
			}
		}
		if fn_name.len > 0 {
			sb.write_string(wire_build_tool_call_tag(fn_name, wire_map_to_json(params)))
			calls++
		}
		pos = rp + 1
	}
	if calls == 0 {
		return raw, 0
	}
	return sb.str(), calls
}

fn translate_tagged_tool_block(raw string, open_prefix string, close_tag string) (string, int) {
	mut out := raw
	mut calls := 0
	for {
		s := out.index(open_prefix) or { break }
		te := out.index_after('>', s) or { break }
		e := out.index_after(close_tag, te + 1) or { break }
		name := extract_attr_value(out[s..te + 1], 'name')
		body := out[te + 1..e].trim_space()
		repl := wire_build_tool_call_tag(name, body)
		out = out[..s] + repl + out[e + close_tag.len..]
		calls++
	}
	return out, calls
}

pub fn translate_wire_dialect(raw string, dialect_in WireDialect) WireTranslationResult {
	d := if dialect_in == .auto_detect { detect_wire_dialect(raw) } else { dialect_in }
	match d {
		.qwen, .auto_detect {
			return WireTranslationResult{
				dialect:          .qwen
				canonical_text:   raw
				translated_calls: raw.count('<tool_call>')
			}
		}
		.dsml {
			c, n := translate_dsml(raw)
			return WireTranslationResult{
				dialect:          .dsml
				canonical_text:   c
				translated_calls: n
			}
		}
		.ernie {
			c := raw.replace('<thought>', '<think>').replace('</thought>', '</think>')
			return WireTranslationResult{
				dialect:          .ernie
				canonical_text:   c
				translated_calls: c.count('<tool_call>')
			}
		}
		.hy4 {
			c, n := translate_tagged_tool_block(raw.replace('<tool_calls>', '').replace('</tool_calls>', ''),
				'<invoke', '</invoke>')
			return WireTranslationResult{
				dialect:          .hy4
				canonical_text:   c
				translated_calls: n
			}
		}
		.atem_gemma {
			c, n := translate_atem_gemma(raw)
			return WireTranslationResult{
				dialect:          .atem_gemma
				canonical_text:   c
				translated_calls: n
			}
		}
		.pipe_tool {
			c := raw.replace('<reasoning>', '<think>').replace('</reasoning>', '</think>').replace('<|tool_call|>',
				'<tool_call>').replace('<|/tool_call|>', '</tool_call>')
			return WireTranslationResult{
				dialect:          .pipe_tool
				canonical_text:   c
				translated_calls: c.count('<tool_call>')
			}
		}
		.ling32 {
			mut out := raw.replace('<|think|>', '<think>').replace('<|/think|>', '</think>')
			mut calls := 0
			for {
				s := out.index('<|call|>') or { break }
				e := out.index_after('<|/call|>', s + '<|call|>'.len) or { break }
				inner := out[s + '<|call|>'.len..e].trim_space()
				if lp := inner.index('(') {
					if inner.ends_with(')') {
						fn_name := inner[..lp].trim_space()
						args := inner[lp + 1..inner.len - 1].trim_space()
						repl := wire_build_tool_call_tag(fn_name, args)
						out = out[..s] + repl + out[e + '<|/call|>'.len..]
						calls++
						continue
					}
				}
				break
			}
			return WireTranslationResult{
				dialect:          .ling32
				canonical_text:   out
				translated_calls: calls
			}
		}
		.xtml {
			c, sb, n := translate_xtml(raw)
			return WireTranslationResult{
				dialect:          .xtml
				canonical_text:   c
				sideband:         sb
				translated_calls: n
			}
		}
		.muse {
			base := raw.replace('<muse_think>', '<think>').replace('</muse_think>', '</think>')
			c, n := translate_tagged_tool_block(base, '<muse_tool', '</muse_tool>')
			return WireTranslationResult{
				dialect:          .muse
				canonical_text:   c
				translated_calls: n
			}
		}
		.mimo {
			c := raw.replace('<mimo_think>', '<think>').replace('</mimo_think>', '</think>').replace('<mimo_call>',
				'<tool_call>').replace('</mimo_call>', '</tool_call>')
			return WireTranslationResult{
				dialect:          .mimo
				canonical_text:   c
				translated_calls: c.count('<tool_call>')
			}
		}
		.mistral {
			c, n := translate_mistral(raw)
			return WireTranslationResult{
				dialect:          .mistral
				canonical_text:   c
				translated_calls: n
			}
		}
		.xml_attr {
			c, n := translate_xml_attr(raw)
			return WireTranslationResult{
				dialect:          .xml_attr
				canonical_text:   c
				translated_calls: n
			}
		}
		.argkey {
			c, n := translate_argkey(raw)
			return WireTranslationResult{
				dialect:          .argkey
				canonical_text:   c
				translated_calls: n
			}
		}
		.channel_json {
			c, n := translate_channel_json(raw)
			return WireTranslationResult{
				dialect:          .channel_json
				canonical_text:   c
				translated_calls: n
			}
		}
		.pythonic {
			c, n := translate_pythonic(raw)
			return WireTranslationResult{
				dialect:          .pythonic
				canonical_text:   c
				translated_calls: n
			}
		}
	}
}
