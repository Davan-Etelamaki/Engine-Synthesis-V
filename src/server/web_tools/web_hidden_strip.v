module web_tools

import strings

// Indirect prompt-injection hidden-HTML & invisible-Unicode stripper.
// Splits Section 7 out of web_fetch_synth.v with strict O(N) scanning,
// zero-allocation fast paths, and fail-closed handling on malformed markup.

const max_hidden_skip_depth = 512

fn is_invisible_smuggling_rune(r rune) bool {
	return r == 0x00AD || r == 0x034F || r == 0x061C || r == 0x180E
		|| (r >= 0x200B && r <= 0x200F) || (r >= 0x202A && r <= 0x202E)
		|| (r >= 0x2060 && r <= 0x2064) || (r >= 0x2066 && r <= 0x2069) || r == 0xFEFF
		|| (r >= 0xE0000 && r <= 0xE007F)
}

fn has_invisible_lead_byte(s string) bool {
	for b in s.bytes() {
		if b == 0xC2 || b == 0xCD || b == 0xD8 || b == 0xE1 || b == 0xE2 || b == 0xEF
			|| b == 0xF3 {
			return true
		}
	}
	return false
}

// strip_unicode_invisibles removes zero-width chars, bidi controls, BOM, soft
// hyphens, combining grapheme joiners, ALM, MVS, and Unicode Tag planes.
pub fn strip_unicode_invisibles(raw string) string {
	if raw.len == 0 || !has_invisible_lead_byte(raw) {
		return raw
	}
	runes := raw.runes()
	mut has_any := false
	for r in runes {
		if is_invisible_smuggling_rune(r) {
			has_any = true
			break
		}
	}
	if !has_any {
		return raw
	}
	mut out := []rune{cap: runes.len}
	for r in runes {
		if !is_invisible_smuggling_rune(r) {
			out << r
		}
	}
	return out.string()
}

// parse_numeric_entity_at parses decimal/hex numeric HTML entities starting at
// start (immediately after "&#") with arbitrary zero padding in O(len), rejecting
// 0, values > U+10FFFF, and UTF-16 surrogates (U+D800..U+DFFF).
fn parse_numeric_entity_at(s string, start int) (int, int, bool) {
	n := s.len
	if start >= n {
		return 0, start, false
	}
	mut j := start
	mut is_hex := false
	if s[j] == `x` || s[j] == `X` {
		is_hex = true
		j++
	}
	digits_start := j
	mut val := u64(0)
	mut overflowed := false
	for j < n {
		b := s[j]
		if b == `;` {
			break
		}
		d := if is_hex {
			hex_nibble_val(b)
		} else if b >= `0` && b <= `9` {
			int(b - `0`)
		} else {
			-1
		}
		if d < 0 {
			return 0, j, false
		}
		if !overflowed {
			if val > u64(0x10FFFF) {
				overflowed = true
			} else {
				val = if is_hex { (val << 4) | u64(d) } else { val * 10 + u64(d) }
				if val > u64(0x10FFFF) {
					overflowed = true
				}
			}
		}
		j++
	}
	if j == digits_start || j >= n || s[j] != `;` {
		return 0, j, false
	}
	if overflowed || val == 0 || val > u64(0x10FFFF) || (val >= 0xD800 && val <= 0xDFFF) {
		return 0, j + 1, false
	}
	return int(val), j + 1, true
}

fn match_named_css_entity(s string, start int) (u8, int, bool) {
	limit := if start + 10 < s.len { start + 10 } else { s.len }
	mut j := start
	for j < limit && s[j] != `;` {
		b := s[j]
		if !((b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`)) {
			return 0, start, false
		}
		j++
	}
	if j >= limit || s[j] != `;` {
		return 0, start, false
	}
	low := s[start..j].to_lower()
	match low {
		'colon' { return `:`, j + 1, true }
		'semi' { return `;`, j + 1, true }
		'tab', 'newline' { return ` `, j + 1, true }
		else { return 0, start, false }
	}
}

fn decode_extra_html_entities(s string) string {
	if !s.contains('&') {
		return s
	}
	mut sb := strings.new_builder(s.len)
	mut i := 0
	for i < s.len {
		if s[i] == `&` && i + 1 < s.len {
			if s[i + 1] == `#` {
				code, next_i, ok := parse_numeric_entity_at(s, i + 2)
				if ok {
					sb.write_string(rune(code).str())
					i = next_i
					continue
				}
				if next_i > i + 2 {
					sb.write_string(s[i..next_i])
					i = next_i
					continue
				}
			} else {
				ch, next_i, ok := match_named_css_entity(s, i + 1)
				if ok {
					sb.write_u8(ch)
					i = next_i
					continue
				}
			}
		}
		sb.write_u8(s[i])
		i++
	}
	return sb.str()
}

// strip_invisible_entities_in_text strips only numeric entities encoding
// invisible smuggling codepoints in text nodes, leaving &lt;/&gt;/&amp; intact.
fn strip_invisible_entities_in_text(s string) string {
	if !s.contains('&#') {
		return s
	}
	mut sb := strings.new_builder(s.len)
	mut i := 0
	for i < s.len {
		if s[i] == `&` && i + 1 < s.len && s[i + 1] == `#` {
			code, next_i, ok := parse_numeric_entity_at(s, i + 2)
			if ok && is_invisible_smuggling_rune(rune(code)) {
				i = next_i
				continue
			}
			if next_i > i + 2 {
				sb.write_string(s[i..next_i])
				i = next_i
				continue
			}
		}
		sb.write_u8(s[i])
		i++
	}
	return sb.str()
}

fn strip_css_comments_and_unescape(raw string) string {
	mut sb := strings.new_builder(raw.len)
	mut i := 0
	n := raw.len
	for i < n {
		if raw[i] == `/` && i + 1 < n && raw[i + 1] == `*` {
			end_c := raw.index_after('*/', i + 2) or { break }
			i = end_c + 2
			continue
		}
		if raw[i] == `\\` && i + 1 < n {
			mut j := i + 1
			mut code := u64(0)
			mut digits := 0
			for j < n && digits < 6 {
				d := hex_nibble_val(raw[j])
				if d < 0 {
					break
				}
				if code <= u64(0x10FFFF) {
					code = (code << 4) | u64(d)
				}
				digits++
				j++
			}
			if digits > 0 {
				if code > 0 && code <= u64(0x10FFFF) && !(code >= 0xD800 && code <= 0xDFFF) {
					sb.write_string(rune(int(code)).str())
				}
				// CSS Syntax L3: hex escape consumes a single CRLF pair or whitespace char.
				if j + 1 < n && raw[j] == `\r` && raw[j + 1] == `\n` {
					j += 2
				} else if j < n && is_ascii_space(raw[j]) {
					j++
				}
				i = j
				continue
			}
			sb.write_u8(raw[i + 1])
			i += 2
			continue
		}
		sb.write_u8(raw[i])
		i++
	}
	return sb.str()
}

fn split_css_decls(raw string) []string {
	mut decls := []string{}
	mut start := 0
	mut quote := u8(0)
	mut escaped := false
	for i := 0; i < raw.len; i++ {
		c := raw[i]
		if escaped {
			escaped = false
			continue
		}
		if quote != 0 {
			if c == `\\` {
				escaped = true
			} else if c == quote {
				quote = 0
			}
			continue
		}
		if c == `/` && i + 1 < raw.len && raw[i + 1] == `*` {
			end_c := raw.index_after('*/', i + 2) or {
				if start < raw.len {
					decls << raw[start..]
				}
				return decls
			}
			i = end_c + 1
			continue
		}
		if c == `\\` {
			escaped = true
			continue
		}
		if c == `"` || c == `'` {
			quote = c
		} else if c == `;` {
			decls << raw[start..i]
			start = i + 1
		}
	}
	if start < raw.len {
		decls << raw[start..]
	}
	return decls
}

fn strip_trailing_important(raw_val string) (string, bool) {
	v := raw_val.trim_space().to_lower()
	imp_tok := 'important'
	if !v.ends_with(imp_tok) {
		return v, false
	}
	mut j := v.len - imp_tok.len
	for j > 0 && is_ascii_space(v[j - 1]) {
		j--
	}
	if j > 0 && v[j - 1] == `!` {
		return v[..j - 1].trim_space(), true
	}
	return v, false
}

fn css_value_is_zero(val string) bool {
	mut s := val.trim_space().to_lower()
	if s.len > 0 && (s[0] == `+` || s[0] == `-`) {
		s = s[1..]
	}
	mut saw_digit := false
	mut saw_dot := false
	mut i := 0
	for i < s.len {
		c := s[i]
		if c >= `0` && c <= `9` {
			saw_digit = true
			if c != `0` {
				return false
			}
			i++
		} else if c == `.` && !saw_dot {
			saw_dot = true
			i++
		} else {
			break
		}
	}
	if !saw_digit {
		return false
	}
	if i < s.len && s[i] == `e` {
		mut j := i + 1 + if i + 1 < s.len && (s[i + 1] == `+` || s[i + 1] == `-`) { 1 } else { 0 }
		start_exp := j
		for j < s.len && s[j] >= `0` && s[j] <= `9` {
			j++
		}
		if j > start_exp {
			i = j
		}
	}
	return s[i..].trim_space() in ['', 'px', 'em', 'rem', 'pt', '%', 'vw', 'vh', 'vmin', 'vmax',
		'ch', 'ex', 'cm', 'mm', 'in', 'pc', 'q', 'svh', 'lvh', 'dvh', 'svw', 'lvw', 'dvw', 'cqw',
		'cqh', 'vi', 'vb']
}

fn css_parse_number_and_unit(val string) (f64, string, bool) {
	mut s := val.trim_space().to_lower()
	if s.len == 0 {
		return 0.0, '', false
	}
	mut sign := 1.0
	if s[0] == `-` {
		sign = -1.0
		s = s[1..]
	} else if s[0] == `+` {
		s = s[1..]
	}
	mut i := 0
	mut saw_digit := false
	mut saw_dot := false
	for i < s.len {
		c := s[i]
		if c >= `0` && c <= `9` {
			saw_digit = true
			i++
		} else if c == `.` && !saw_dot {
			saw_dot = true
			i++
		} else {
			break
		}
	}
	if !saw_digit {
		return 0.0, '', false
	}
	num := s[..i].f64() * sign
	return num, s[i..].trim_space(), true
}

fn css_color_is_transparent(val string) bool {
	v := val.trim_space().to_lower()
	if v == 'transparent' {
		return true
	}
	if v.starts_with('#') {
		hex := v[1..]
		if hex.len == 4 {
			return hex[3] == `0`
		}
		if hex.len == 8 {
			return hex[6] == `0` && hex[7] == `0`
		}
		return false
	}
	open := v.index('(') or { return false }
	close := v.last_index(')') or { return false }
	if close <= open {
		return false
	}
	fn_name := v[..open].trim_space()
	args := v[open + 1..close].trim_space()
	if fn_name in ['rgb', 'rgba', 'hsl', 'hsla'] {
		if slash := args.index('/') {
			return css_value_is_zero(args[slash + 1..])
		}
		parts := args.split(',')
		if parts.len == 4 {
			return css_value_is_zero(parts[3])
		}
	}
	return false
}

fn css_clip_hides(prop string, val string) bool {
	v := val.trim_space().to_lower()
	open := v.index('(') or { return false }
	close := v.last_index(')') or { return false }
	if close <= open {
		return false
	}
	fn_name := v[..open].trim_space()
	inner := v[open + 1..close].trim_space()
	if prop == 'clip' && fn_name == 'rect' {
		raw_parts := if inner.contains(',') {
			inner.split(',')
		} else {
			inner.split_any(' \t\n\r\f\v')
		}
		mut parts := []string{}
		for p in raw_parts {
			pt := p.trim_space()
			if pt.len > 0 {
				parts << pt
			}
		}
		if parts.len == 4 {
			return parts.all(css_value_is_zero(it))
		}
		return false
	}
	if prop == 'clip-path' && fn_name == 'inset' {
		head := inner.all_before('round').trim_space()
		mut pcts := []f64{}
		for tok in head.split_any(' \t\n\r\f\v') {
			t := tok.trim_space()
			if t.len == 0 {
				continue
			}
			num, unit, ok := css_parse_number_and_unit(t)
			if !ok || unit != '%' {
				return false
			}
			pcts << num
		}
		if pcts.len == 1 {
			return pcts[0] >= 50.0
		}
		if pcts.len == 2 {
			return pcts[0] >= 50.0 || pcts[1] >= 50.0
		}
		if pcts.len == 3 {
			return (pcts[0] + pcts[2]) >= 100.0 || pcts[1] >= 50.0
		}
		if pcts.len == 4 {
			return (pcts[0] + pcts[2]) >= 100.0 || (pcts[1] + pcts[3]) >= 100.0
		}
	}
	return false
}

fn css_fn_has_zero_arg(val string, names []string) bool {
	v := val.trim_space().to_lower()
	mut i := 0
	for i < v.len {
		open := v.index_after('(', i) or { break }
		close := v.index_after(')', open + 1) or { break }
		mut ns := open
		for ns > i && ((v[ns - 1] >= `a` && v[ns - 1] <= `z`) || (v[ns - 1] >= `0`
			&& v[ns - 1] <= `9`)) {
			ns--
		}
		fn_name := v[ns..open]
		if fn_name in names {
			for part in v[open + 1..close].split(',') {
				if css_value_is_zero(part) {
					return true
				}
			}
		}
		i = close + 1
	}
	return false
}

fn css_offset_offscreen(val string) bool {
	num, unit, ok := css_parse_number_and_unit(val)
	if !ok {
		return false
	}
	return (unit == 'px' && num <= -999.0) || ((unit == 'em' || unit == 'rem') && num <= -60.0)
}

fn inline_style_hides_element(raw_style string) bool {
	if raw_style.len == 0 {
		return false
	}
	// Split declarations before CSS hex unescaping so \27 or \" cannot break quotes.
	pre := strip_unicode_invisibles(decode_extra_html_entities(raw_style))
	mut vals := map[string]string{}
	mut imp := map[string]bool{}
	for raw_decl in split_css_decls(pre) {
		decl := strip_unicode_invisibles(strip_css_comments_and_unescape(raw_decl))
		colon := decl.index(':') or { continue }
		prop := decl[..colon].trim_space().to_lower()
		if prop !in ['display', 'visibility', 'content-visibility', 'opacity', 'font-size', 'color',
			'clip', 'clip-path', 'transform', 'filter', 'text-indent', 'left', 'top'] {
			continue
		}
		val, is_imp := strip_trailing_important(decl[colon + 1..])
		if is_imp || !(imp[prop] or { false }) {
			vals[prop] = val
			if is_imp {
				imp[prop] = true
			}
		}
	}
	if (vals['display'] or { '' }) == 'none' {
		return true
	}
	vis := vals['visibility'] or { '' }
	if vis == 'hidden' || vis == 'collapse' {
		return true
	}
	if (vals['content-visibility'] or { '' }) == 'hidden' {
		return true
	}
	if v := vals['opacity'] {
		if css_value_is_zero(v) {
			return true
		}
	}
	if v := vals['font-size'] {
		if css_value_is_zero(v) {
			return true
		}
	}
	if v := vals['color'] {
		if css_color_is_transparent(v) {
			return true
		}
	}
	if v := vals['clip'] {
		if css_clip_hides('clip', v) {
			return true
		}
	}
	if v := vals['clip-path'] {
		if css_clip_hides('clip-path', v) {
			return true
		}
	}
	if v := vals['transform'] {
		if css_fn_has_zero_arg(v, ['scale', 'scale3d', 'scalex', 'scaley']) {
			return true
		}
	}
	if v := vals['filter'] {
		if css_fn_has_zero_arg(v, ['opacity']) {
			return true
		}
	}
	for prop in ['text-indent', 'left', 'top'] {
		if v := vals[prop] {
			if css_offset_offscreen(v) {
				return true
			}
		}
	}
	return false
}

fn svg_attrs_hide_element(tag string, attrs map[string]string) bool {
	if strip_unicode_invisibles(attrs['display'] or { '' }).trim_space().to_lower() == 'none' {
		return true
	}
	vis := strip_unicode_invisibles(attrs['visibility'] or { '' }).trim_space().to_lower()
	if vis == 'hidden' || vis == 'collapse' {
		return true
	}
	for k in ['opacity', 'fill-opacity', 'font-size'] {
		if v := attrs[k] {
			if css_value_is_zero(strip_unicode_invisibles(v)) {
				return true
			}
		}
	}
	if tag == 'svg' {
		w := strip_unicode_invisibles(attrs['width'] or { '' })
		h := strip_unicode_invisibles(attrs['height'] or { '' })
		return (w.len > 0 && css_value_is_zero(w)) || (h.len > 0 && css_value_is_zero(h))
	}
	return false
}

fn should_strip_hidden_element(tag string, attrs map[string]string, in_svg bool) bool {
	if 'hidden' in attrs || inline_style_hides_element(attrs['style'] or { '' }) {
		return true
	}
	if (in_svg || tag == 'svg') && svg_attrs_hide_element(tag, attrs) {
		return true
	}
	aria := strip_unicode_invisibles(decode_extra_html_entities(attrs['aria-hidden'] or { '' })).trim_space().to_lower()
	if aria == 'true' {
		cls := strip_unicode_invisibles(decode_extra_html_entities(attrs['class'] or { '' })).to_lower()
		for tok in cls.split_any(' \t\n\r\f\v') {
			if tok in ['sr-only', 'visually-hidden', 'screen-reader', 'screen-reader-text', 'd-none',
				'hidden', 'invisible'] {
				return true
			}
		}
		if svg_attrs_hide_element(tag, attrs) {
			return true
		}
	}
	return false
}

fn is_hidden_raw_tag(tag string) bool {
	return tag in ['script', 'style', 'noscript', 'noframes', 'noembed', 'xmp', 'plaintext', 'iframe']
}

fn ascii_lower_byte(b u8) u8 {
	return if b >= `A` && b <= `Z` { b + 32 } else { b }
}

// find_raw_close_tag scans s case-insensitively in O(N) with zero allocations.
fn find_raw_close_tag(s string, start int, tag string) int {
	n := s.len
	tlen := tag.len
	if start >= n || tlen == 0 {
		return -1
	}
	mut i := start
	for i + 2 + tlen < n {
		if s[i] == `<` && s[i + 1] == `/` {
			mut matched := true
			for k := 0; k < tlen; k++ {
				if ascii_lower_byte(s[i + 2 + k]) != tag[k] {
					matched = false
					break
				}
			}
			if matched {
				abs_after := i + 2 + tlen
				b := s[abs_after]
				if b == `>` || is_ascii_space(b) || b == `/` {
					gt := find_tag_close(s, abs_after)
					if gt < 0 {
						return -1
					}
					return gt + 1
				}
			}
		}
		i++
	}
	return -1
}

// strip_hidden_html_and_invisibles removes indirect prompt-injection vectors
// before HTML-to-text conversion: zero-width/bidi/BOM/tag/soft-hyphen
// invisibles (incl. numeric entity forms in text nodes), comments (unclosed
// fails closed), raw non-rendered tags, nested templates, and hidden elements.
pub fn strip_hidden_html_and_invisibles(raw_html string) string {
	if raw_html.len == 0 {
		return ''
	}
	s := strip_unicode_invisibles(raw_html)
	if s.len == 0 {
		return ''
	}
	mut sb := strings.new_builder(s.len)
	mut skip_stack := []string{}
	mut svg_depth := 0
	mut i := 0
	n := s.len
	for i < n {
		lt := s.index_after('<', i) or {
			if skip_stack.len == 0 {
				sb.write_string(strip_invisible_entities_in_text(s[i..]))
			}
			break
		}
		if skip_stack.len == 0 && lt > i {
			sb.write_string(strip_invisible_entities_in_text(s[i..lt]))
		}
		if lt + 4 <= n && s[lt..lt + 4] == '<!--' {
			end_c := s.index_after('-->', lt + 4) or { break }
			i = end_c + 3
			continue
		}
		if lt + 1 < n && (s[lt + 1] == `!` || s[lt + 1] == `?`) {
			gt := find_tag_close(s, lt + 2)
			if gt < 0 {
				break
			}
			if skip_stack.len == 0 {
				sb.write_string(s[lt..gt + 1])
			}
			i = gt + 1
			continue
		}
		if lt + 1 < n && s[lt + 1] == `/` {
			gt := find_tag_close(s, lt + 2)
			if gt < 0 {
				break
			}
			close_tag := s[lt + 2..gt].trim_space().to_lower()
			if skip_stack.len > 0 {
				for k := skip_stack.len - 1; k >= 0; k-- {
					if skip_stack[k] == close_tag {
						skip_stack.trim(k)
						break
					}
				}
			} else {
				if close_tag == 'svg' && svg_depth > 0 {
					svg_depth--
				}
				sb.write_string(s[lt..gt + 1])
			}
			i = gt + 1
			continue
		}
		mut t_pos := lt + 1
		if t_pos >= n || !is_tag_name_char(s[t_pos]) {
			if skip_stack.len == 0 {
				sb.write_u8(`<`)
			}
			i = lt + 1
			continue
		}
		for t_pos < n && is_tag_name_char(s[t_pos]) {
			t_pos++
		}
		tag_name := s[lt + 1..t_pos].to_lower()
		gt := find_tag_close(s, t_pos)
		if gt < 0 {
			// Fail closed on any unclosed opening tag.
			break
		}
		attrs, self_closing := parse_html_attrs(if gt > t_pos { s[t_pos..gt] } else { '' })
		if is_hidden_raw_tag(tag_name) {
			if tag_name == 'plaintext' {
				break
			}
			if self_closing {
				i = gt + 1
				continue
			}
			next_pos := find_raw_close_tag(s, gt + 1, tag_name)
			if next_pos < 0 {
				break
			}
			i = next_pos
			continue
		}
		if skip_stack.len > 0 {
			if !self_closing && !is_void_html_tag(tag_name) {
				if skip_stack.len >= max_hidden_skip_depth {
					break
				}
				skip_stack << tag_name
			}
			i = gt + 1
			continue
		}
		if tag_name == 'template' || should_strip_hidden_element(tag_name, attrs, svg_depth > 0) {
			if !self_closing && !is_void_html_tag(tag_name) {
				skip_stack << tag_name
			}
			i = gt + 1
			continue
		}
		if tag_name == 'svg' && !self_closing {
			svg_depth++
		}
		sb.write_string(s[lt..gt + 1])
		i = gt + 1
	}
	return sb.str()
}
