module main

enum Lang {
	lang_v
	lang_c
	lang_js
	lang_sh
}

@[inline]
fn is_ident_start(c u8) bool {
	return (c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || c == `_`
}

@[inline]
fn is_ident_char(c u8) bool {
	return (c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || (c >= `0` && c <= `9`) || c == `_`
}

@[inline]
fn is_alnum(c u8) bool {
	return (c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || (c >= `0` && c <= `9`)
}

@[inline]
fn is_digit(c u8) bool {
	return c >= `0` && c <= `9`
}

@[inline]
fn is_space(c u8) bool {
	return c == ` ` || c == `\t` || c == `\r`
}

// Single-pass comment and string literal stripper preserving newlines.
// For V, preserves executable code inside ${...} string interpolation blocks,
// handles nested /* /* */ */ block comments, raw strings r'...' / r"...",
// and backtick rune literals (`"`, `'`).
fn strip_to_code_bytes(data []u8, lang Lang) []u8 {
	n := data.len
	mut out := []u8{len: n, init: ` `}
	match lang {
		.lang_v {
			strip_v_into(data, mut out)
		}
		.lang_c {
			strip_c_into(data, mut out)
		}
		.lang_js {
			strip_js_into(data, mut out)
		}
		.lang_sh {
			strip_sh_into(data, mut out)
		}
	}
	return out
}

fn strip_v_into(data []u8, mut out []u8) {
	n := data.len
	mut i := 0
	mut blk_depth := 0
	mut in_str := u8(0)
	mut str_raw := false
	mut interp_q := []u8{cap: 8}
	mut interp_brace := []int{cap: 8}

	for i < n {
		c := data[i]
		if c == `\n` {
			out[i] = `\n`
		}
		if blk_depth > 0 {
			if c == `/` && i + 1 < n && data[i + 1] == `*` {
				blk_depth++
				i += 2
				continue
			}
			if c == `*` && i + 1 < n && data[i + 1] == `/` {
				blk_depth--
				i += 2
				continue
			}
			i++
			continue
		}
		if in_str != 0 {
			if str_raw {
				if c == in_str {
					in_str = 0
					str_raw = false
				}
				i++
				continue
			}
			if c == `\\` && i + 1 < n {
				if data[i + 1] == `\n` {
					out[i + 1] = `\n`
				}
				i += 2
				continue
			}
			if c == `$` && i + 1 < n && data[i + 1] == `{` {
				interp_q << in_str
				interp_brace << 1
				in_str = 0
				i += 2
				continue
			}
			if c == in_str {
				in_str = 0
			}
			i++
			continue
		}
		// Normal code state
		if c == `/` && i + 1 < n {
			nx := data[i + 1]
			if nx == `/` {
				i += 2
				for i < n && data[i] != `\n` {
					i++
				}
				continue
			}
			if nx == `*` {
				blk_depth = 1
				i += 2
				continue
			}
		}
		if c == u8(96) {
			i++
			if i < n && data[i] == `\\` && i + 1 < n {
				i += 2
			}
			for i < n && data[i] != u8(96) && data[i] != `\n` {
				i++
			}
			if i < n && data[i] == u8(96) {
				i++
			}
			continue
		}
		if c == `r` && i + 1 < n && (data[i + 1] == `'` || data[i + 1] == `"`) {
			prev_is_id := i > 0 && is_ident_char(data[i - 1])
			if !prev_is_id {
				in_str = data[i + 1]
				str_raw = true
				i += 2
				continue
			}
		}
		if c == `'` || c == `"` {
			in_str = c
			str_raw = false
			i++
			continue
		}
		if interp_brace.len > 0 {
			if c == `{` {
				interp_brace[interp_brace.len - 1]++
				out[i] = c
				i++
				continue
			}
			if c == `}` {
				interp_brace[interp_brace.len - 1]--
				if interp_brace[interp_brace.len - 1] == 0 {
					interp_brace.pop()
					in_str = interp_q.pop()
					str_raw = false
					i++
					continue
				}
				out[i] = c
				i++
				continue
			}
		}
		out[i] = c
		i++
	}
}

fn strip_c_into(data []u8, mut out []u8) {
	n := data.len
	mut i := 0
	mut in_blk := false
	mut in_str := u8(0)
	for i < n {
		c := data[i]
		if c == `\n` {
			out[i] = `\n`
		}
		if in_blk {
			if c == `*` && i + 1 < n && data[i + 1] == `/` {
				in_blk = false
				i += 2
				continue
			}
			i++
			continue
		}
		if in_str != 0 {
			if c == `\\` && i + 1 < n {
				if data[i + 1] == `\n` {
					out[i + 1] = `\n`
				}
				i += 2
				continue
			}
			if c == in_str {
				in_str = 0
			}
			i++
			continue
		}
		if c == `/` && i + 1 < n {
			nx := data[i + 1]
			if nx == `/` {
				i += 2
				for i < n && data[i] != `\n` {
					i++
				}
				continue
			}
			if nx == `*` {
				in_blk = true
				i += 2
				continue
			}
		}
		if c == `'` || c == `"` {
			in_str = c
			i++
			continue
		}
		out[i] = c
		i++
	}
}

fn strip_js_into(data []u8, mut out []u8) {
	n := data.len
	mut i := 0
	mut in_blk := false
	mut in_str := u8(0)
	mut last_sig := u8(0)
	for i < n {
		c := data[i]
		if c == `\n` {
			out[i] = `\n`
		}
		if in_blk {
			if c == `*` && i + 1 < n && data[i + 1] == `/` {
				in_blk = false
				i += 2
				continue
			}
			i++
			continue
		}
		if in_str != 0 {
			if c == `\\` && i + 1 < n {
				if data[i + 1] == `\n` {
					out[i + 1] = `\n`
				}
				i += 2
				continue
			}
			if c == in_str {
				in_str = 0
			}
			i++
			continue
		}
		if c == `/` && i + 1 < n {
			nx := data[i + 1]
			if nx == `/` {
				i += 2
				for i < n && data[i] != `\n` {
					i++
				}
				continue
			}
			if nx == `*` {
				in_blk = true
				i += 2
				continue
			}
			// Heuristic for JS regex literal /.../flags
			if last_sig == 0 || last_sig == `(` || last_sig == `,` || last_sig == `=`
				|| last_sig == `:` || last_sig == `[` || last_sig == `!` || last_sig == `&`
				|| last_sig == `|` || last_sig == `?` || last_sig == `{` || last_sig == `}`
				|| last_sig == `;` {
				i++
				mut in_cls := false
				for i < n && data[i] != `\n` {
					rc := data[i]
					if rc == `\\` && i + 1 < n {
						i += 2
						continue
					}
					if rc == `[` {
						in_cls = true
					} else if rc == `]` {
						in_cls = false
					} else if rc == `/` && !in_cls {
						i++
						for i < n && ((data[i] >= `a` && data[i] <= `z`)
							|| (data[i] >= `A` && data[i] <= `Z`)) {
							i++
						}
						break
					}
					i++
				}
				last_sig = `)`
				continue
			}
		}
		if c == `'` || c == `"` || c == u8(96) {
			in_str = c
			last_sig = `)`
			i++
			continue
		}
		out[i] = c
		if !is_space(c) && c != `\n` {
			last_sig = c
		}
		i++
	}
}

fn strip_sh_into(data []u8, mut out []u8) {
	n := data.len
	mut i := 0
	mut in_str := u8(0)
	for i < n {
		c := data[i]
		if c == `\n` {
			out[i] = `\n`
		}
		if in_str != 0 {
			if in_str == `"` && c == `\\` && i + 1 < n {
				if data[i + 1] == `\n` {
					out[i + 1] = `\n`
				}
				i += 2
				continue
			}
			if c == in_str {
				in_str = 0
			}
			i++
			continue
		}
		if c == `#` && (i == 0 || is_space(data[i - 1]) || data[i - 1] == `\n` || data[i - 1] == `;`) {
			i++
			for i < n && data[i] != `\n` {
				i++
			}
			continue
		}
		if c == `'` || c == `"` {
			in_str = c
			i++
			continue
		}
		out[i] = c
		i++
	}
}

// Fast zero-allocation-for-duplicates identifier extractor over stripped code bytes.
fn extract_idents_into(code []u8, mut seen map[string]bool) {
	n := code.len
	mut i := 0
	for i < n {
		if is_ident_char(code[i]) {
			start := i
			i++
			for i < n && is_ident_char(code[i]) {
				i++
			}
			view := unsafe { tos(&code[start], i - start) }
			if view !in seen {
				seen[view.clone()] = true
			}
		} else {
			i++
		}
	}
}
