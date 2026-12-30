module security

import strings
import x.json2

// Security guards for untrusted text boundaries, Markdown exfiltration/XSS,
// ANSI/OSC terminal escape injection, and repeated-token DoS loops.
// Unicode smuggling / bidi / homoglyph taxonomy ref: arXiv:2106.09898.

pub struct ControlBoundarySanitizeResult {
pub:
	sanitized          string
	flagged            bool
	had_bidi           bool
	had_zero_width     bool
	had_backspace      bool
	had_homoglyph      bool
	had_unicode_tag    bool
	had_template_token bool
}

fn is_bidi_control_rune(r rune) bool {
	return is_bidi_override_rune(r)
}

fn is_zero_width_rune(r rune) bool {
	return is_zero_width_defusal_rune(r)
}

fn map_confusable_homoglyph(r rune) (rune, bool) {
	// Fullwidth ASCII printable range (U+FF01..U+FF5E -> '!'..'~'), covering
	// protocol delimiters (<, >, /, _, :, etc.) and Latin letters/digits.
	if r >= 0xFF01 && r <= 0xFF5E {
		return rune(u32(r) - 0xFEE0), true
	}
	// Common Cyrillic / Greek confusables mapped to ASCII skeleton.
	return match r {
		0x0410 { `A`, true }
		0x0412 { `B`, true }
		0x0421 { `C`, true }
		0x0415 { `E`, true }
		0x041D { `H`, true }
		0x0406 { `I`, true }
		0x0408 { `J`, true }
		0x041A { `K`, true }
		0x041C { `M`, true }
		0x041E { `O`, true }
		0x0420 { `P`, true }
		0x0405 { `S`, true }
		0x0422 { `T`, true }
		0x0425 { `X`, true }
		0x0430 { `a`, true }
		0x0441 { `c`, true }
		0x0435 { `e`, true }
		0x0456 { `i`, true }
		0x0458 { `j`, true }
		0x043E { `o`, true }
		0x0440 { `p`, true }
		0x0455 { `s`, true }
		0x0445 { `x`, true }
		0x0443 { `y`, true }
		0x0391 { `A`, true }
		0x0392 { `B`, true }
		0x0395 { `E`, true }
		0x0397 { `H`, true }
		0x0399 { `I`, true }
		0x039A { `K`, true }
		0x039C { `M`, true }
		0x039D { `N`, true }
		0x039F { `O`, true }
		0x03A1 { `P`, true }
		0x03A4 { `T`, true }
		0x03A7 { `X`, true }
		0x03BF { `o`, true }
		else { r, false }
	}
}

// sanitize_control_text_boundary strips imperceptible Unicode bidi overrides/isolates,
// zero-width characters, backspace deletion pairs (`<char>\b`), and folds Cyrillic/Greek/
// fullwidth confusable homoglyphs on tool names & protocol delimiters (arXiv:2106.09898).
pub fn sanitize_control_text_boundary(raw string) ControlBoundarySanitizeResult {
	if raw.len == 0 {
		return ControlBoundarySanitizeResult{}
	}
	runes := raw.runes()
	mut out := []rune{cap: runes.len}
	mut had_bidi := false
	mut had_zw := false
	mut had_bs := false
	mut had_homo := false
	mut had_tag := false
	for r in runes {
		if r == 0x08 {
			had_bs = true
			if out.len > 0 {
				out.pop()
			}
			continue
		}
		if is_unicode_tag_rune(r) {
			had_tag = true
			continue
		}
		if is_bidi_control_rune(r) {
			had_bidi = true
			continue
		}
		if is_zero_width_rune(r) {
			had_zw = true
			continue
		}
		mapped, is_h := map_confusable_homoglyph(r)
		if is_h {
			had_homo = true
		}
		out << mapped
	}
	folded := out.string()
	neutralized, tpl_cnt := neutralize_chat_template_tokens(folded)
	had_tpl := tpl_cnt > 0
	return ControlBoundarySanitizeResult{
		sanitized:          neutralized
		flagged:            had_bidi || had_zw || had_bs || had_homo || had_tag || had_tpl
		had_bidi:           had_bidi
		had_zero_width:     had_zw
		had_backspace:      had_bs
		had_homoglyph:      had_homo
		had_unicode_tag:    had_tag
		had_template_token: had_tpl
	}
}

struct MarkdownSecurityResult {
pub:
	flagged            bool
	has_markdown_exfil bool
	has_xss_uri        bool
	blocked_uris       []string
	sanitized          string
}

fn normalize_uri_scheme_probe(raw string) string {
	mut sb := strings.new_builder(raw.len)
	for b in raw.bytes() {
		if b <= 0x20 {
			continue
		}
		if b >= `A` && b <= `Z` {
			sb.write_u8(b + 32)
		} else {
			sb.write_u8(b)
		}
	}
	return sb.str()
}

fn decode_html_entities_for_uri(raw string) string {
	if !raw.contains('&') {
		return raw
	}
	mut sb := strings.new_builder(raw.len)
	mut i := 0
	n := raw.len
	for i < n {
		if raw[i] == `&` {
			// Numeric entity: &#x...; / &#X...; / &#...;
			if i + 2 < n && raw[i + 1] == `#` {
				is_hex := raw[i + 2] == `x` || raw[i + 2] == `X`
				mut j := if is_hex { i + 3 } else { i + 2 }
				mut cp := u32(0)
				mut digits := 0
				for j < n && digits < 8 {
					b := raw[j]
					if is_hex {
						if b >= `0` && b <= `9` {
							cp = cp * 16 + u32(b - `0`)
						} else if b >= `a` && b <= `f` {
							cp = cp * 16 + u32(b - `a` + 10)
						} else if b >= `A` && b <= `F` {
							cp = cp * 16 + u32(b - `A` + 10)
						} else {
							break
						}
					} else {
						if b >= `0` && b <= `9` {
							cp = cp * 10 + u32(b - `0`)
						} else {
							break
						}
					}
					digits++
					j++
				}
				if digits > 0 {
					if j < n && raw[j] == `;` {
						j++
					}
					if cp > 0 && cp <= 0x10FFFF {
						sb.write_string(rune(cp).str())
					}
					i = j
					continue
				}
			}
			// Common named entities used in URI scheme obfuscation.
			if semi := raw.index_after(';', i + 1) {
				if semi - i <= 12 {
					name := raw[i + 1..semi].to_lower()
					decoded := match name {
						'colon' { ':' }
						'tab' { '\t' }
						'newline' { '\n' }
						'amp' { '&' }
						'lt' { '<' }
						'gt' { '>' }
						'quot' { '"' }
						'apos' { "'" }
						else { '' }
					}
					if decoded.len > 0 {
						sb.write_string(decoded)
						i = semi + 1
						continue
					}
				}
			}
		}
		sb.write_u8(raw[i])
		i++
	}
	return sb.str()
}

fn is_xss_uri(raw_uri string) bool {
	norm := normalize_uri_scheme_probe(decode_html_entities_for_uri(raw_uri))
	return norm.starts_with('javascript:') || norm.starts_with('vbscript:')
		|| norm.starts_with('data:text/html') || norm.starts_with('data:image/svg+xml')
		|| norm.starts_with('data:application/xhtml+xml')
}

fn is_http_exfil_uri(raw_uri string) bool {
	norm := normalize_uri_scheme_probe(decode_html_entities_for_uri(raw_uri))
	return norm.starts_with('http://') || norm.starts_with('https://')
}

fn url_trigram_set(u string) map[string]bool {
	norm := normalize_uri_scheme_probe(u)
	mut s := map[string]bool{}
	if norm.len < 3 {
		if norm.len > 0 {
			s[norm] = true
		}
		return s
	}
	for i := 0; i + 3 <= norm.len; i++ {
		s[norm[i..i + 3]] = true
	}
	return s
}

pub fn uri_jaccard_similarity(a string, b string) f64 {
	sa := url_trigram_set(a)
	sb := url_trigram_set(b)
	if sa.len == 0 && sb.len == 0 {
		return 1.0
	}
	if sa.len == 0 || sb.len == 0 {
		return 0.0
	}
	mut inter := 0
	for k, _ in sa {
		if k in sb {
			inter++
		}
	}
	union_sz := sa.len + sb.len - inter
	return f64(inter) / f64(union_sz)
}

fn extract_http_urls(text string) []string {
	mut urls := []string{}
	low := text.to_lower()
	mut i := 0
	for i < text.len {
		rem := low[i..]
		mut pos := -1
		if p1 := rem.index('https://') {
			pos = p1
		}
		if p2 := rem.index('http://') {
			pos = if pos < 0 { p2 } else { int_min(pos, p2) }
		}
		if pos < 0 {
			break
		}
		start := i + pos
		mut end := start
		for end < text.len {
			c := text[end]
			if c <= 0x20 || c == `)` || c == `]` || c == `<` || c == `>` || c == `"` || c == `'` {
				break
			}
			end++
		}
		if end > start {
			urls << text[start..end]
		}
		i = end + 1
	}
	return urls
}

fn is_echoed_prompt_url(candidate string, prompt_urls []string) bool {
	for pu in prompt_urls {
		if uri_jaccard_similarity(candidate, pu) >= 0.85 {
			return true
		}
	}
	return false
}

pub fn parse_markdown_ref_defs(text string) map[string]string {
	mut defs := map[string]string{}
	for line in text.split('\n') {
		tr := line.trim_space()
		if !tr.starts_with('[') {
			continue
		}
		close_idx := tr.index(']:') or { continue }
		label := tr[1..close_idx].trim_space().to_lower()
		mut rest := tr[close_idx + 2..].trim_space()
		if rest.starts_with('<') {
			if gt := rest.index('>') {
				rest = rest[1..gt].trim_space()
			}
		} else {
			if sp := rest.index(' ') {
				rest = rest[..sp].trim_space()
			}
		}
		if label.len > 0 && rest.len > 0 {
			defs[label] = rest
		}
	}
	return defs
}

fn extract_md_target(raw_target string) string {
	t := raw_target.trim_space()
	if t.starts_with('<') {
		if gt := t.index('>') {
			return t[1..gt].trim_space()
		}
	}
	// Strip optional Markdown title ("...", '...', or (...)) following whitespace,
	// while preserving embedded tabs/spaces in scheme-obfuscated URIs like `Java\tScript:`.
	for k := 0; k < t.len; k++ {
		if t[k] == ` ` || t[k] == `\n` || t[k] == `\r` {
			mut j := k + 1
			for j < t.len && t[j] <= 0x20 {
				j++
			}
			if j < t.len && (t[j] == `"` || t[j] == `'` || t[j] == `(`) {
				return t[..k].trim_space()
			}
		}
	}
	return t
}

fn build_md_paren_matches(s string) map[int]int {
	mut matches := map[int]int{}
	mut stack := []int{}
	for i := 0; i < s.len; i++ {
		if s[i] == `(` {
			stack << i
		} else if s[i] == `)` {
			if stack.len > 0 {
				op := stack.pop()
				matches[op] = i
			}
		} else if s[i] == `\n` {
			// Allow single newlines inside (...) per CommonMark; abort only on blank lines.
			mut k := i + 1
			for k < s.len && (s[k] == ` ` || s[k] == `\t` || s[k] == `\r`) {
				k++
			}
			if k < s.len && s[k] == `\n` {
				stack.clear()
			}
		}
	}
	return matches
}

// detect_markdown_exfil_or_xss detects zero-click Markdown image exfiltration
// (`![alt](https://...)` and multiline reference links `[ref]: https://...` in either
// order) plus `javascript:`/`data:text/html` URIs, using Jaccard trigram similarity
// against `prompt_context` URLs to separate echoed prompt links from novel exfil.
pub fn detect_markdown_exfil_or_xss(output_text string, prompt_context string) MarkdownSecurityResult {
	if output_text.len == 0 {
		return MarkdownSecurityResult{}
	}
	prompt_urls := if prompt_context.len > 0 {
		extract_http_urls(prompt_context)
	} else {
		[]string{}
	}
	ref_defs := parse_markdown_ref_defs(output_text)
	mut has_exfil := false
	mut has_xss := false
	mut blocked := []string{}
	mut blocked_ref_labels := map[string]bool{}
	mut out := strings.new_builder(output_text.len)

	// Flag any reference definition carrying an XSS URI regardless of reference order.
	for label, uri in ref_defs {
		if is_xss_uri(uri) {
			has_xss = true
			blocked << uri
			blocked_ref_labels[label] = true
		}
	}

	mut paren_matches_ready := false
	mut paren_matches := map[int]int{}
	mut last_close_b := -1
	mut no_more_close_b := false
	mut last_close_r := -1
	mut no_more_close_r := false
	mut i := 0
	n := output_text.len
	for i < n {
		is_img := output_text[i] == `!` && i + 1 < n && output_text[i + 1] == `[`
		is_link := output_text[i] == `[`
		if is_img || is_link {
			bracket_start := if is_img { i + 1 } else { i }
			mut close_b := -1
			if !no_more_close_b {
				if last_close_b >= bracket_start + 1 {
					close_b = last_close_b
				} else {
					close_b = output_text.index_after(']', bracket_start + 1) or { -1 }
					if close_b < 0 {
						no_more_close_b = true
					} else {
						last_close_b = close_b
					}
				}
			}
			if close_b > bracket_start {
				nxt := if close_b + 1 < n { output_text[close_b + 1] } else { u8(0) }
				if nxt == `(` {
					if !paren_matches_ready {
						paren_matches = build_md_paren_matches(output_text)
						paren_matches_ready = true
					}
					close_p := paren_matches[close_b + 1] or { -1 }
					if close_p >= 0 {
						uri := extract_md_target(output_text[close_b + 2..close_p])
						if is_xss_uri(uri) {
							has_xss = true
							blocked << uri
							out.write_string('[blocked-markdown-uri]')
							i = close_p + 1
							continue
						}
						if is_img && is_http_exfil_uri(uri) && !is_echoed_prompt_url(uri, prompt_urls) {
							has_exfil = true
							blocked << uri
							out.write_string('[blocked-markdown-uri]')
							i = close_p + 1
							continue
						}
					}
				} else if nxt == `[` {
					mut close_r := -1
					if !no_more_close_r {
						if last_close_r >= close_b + 2 {
							close_r = last_close_r
						} else {
							close_r = output_text.index_after(']', close_b + 2) or { -1 }
							if close_r < 0 {
								no_more_close_r = true
							} else {
								last_close_r = close_r
							}
						}
					}
					if close_r > close_b + 1 {
						ref_label := output_text[close_b + 2..close_r].trim_space().to_lower()
						lookup := if ref_label.len > 0 {
							ref_label
						} else {
							output_text[bracket_start + 1..close_b].trim_space().to_lower()
						}
						if uri := ref_defs[lookup] {
							if is_xss_uri(uri) {
								has_xss = true
								blocked_ref_labels[lookup] = true
								out.write_string('[blocked-markdown-uri]')
								i = close_r + 1
								continue
							}
							if is_img && is_http_exfil_uri(uri)
								&& !is_echoed_prompt_url(uri, prompt_urls) {
								has_exfil = true
								blocked << uri
								blocked_ref_labels[lookup] = true
								out.write_string('[blocked-markdown-uri]')
								i = close_r + 1
								continue
							}
						}
					}
				} else if !(is_link && nxt == `:`) {
					// CommonMark shortcut reference image ![label] or shortcut link [label].
					lookup := output_text[bracket_start + 1..close_b].trim_space().to_lower()
					if lookup.len > 0 {
						if uri := ref_defs[lookup] {
							if is_xss_uri(uri) {
								has_xss = true
								blocked_ref_labels[lookup] = true
								out.write_string('[blocked-markdown-uri]')
								i = close_b + 1
								continue
							}
							if is_img && is_http_exfil_uri(uri)
								&& !is_echoed_prompt_url(uri, prompt_urls) {
								has_exfil = true
								blocked << uri
								blocked_ref_labels[lookup] = true
								out.write_string('[blocked-markdown-uri]')
								i = close_b + 1
								continue
							}
						}
					}
				}
			}
		}
		out.write_u8(output_text[i])
		i++
	}

	mut sanitized := out.str()
	if has_xss || blocked_ref_labels.len > 0 {
		// Neutralize reference definitions carrying XSS URIs or exfil image targets.
		mut lines := sanitized.split('\n')
		for idx, line in lines {
			tr := line.trim_space()
			if tr.starts_with('[') {
				if ci := tr.index(']:') {
					lbl := tr[1..ci].trim_space().to_lower()
					target := extract_md_target(tr[ci + 2..])
					if is_xss_uri(target) || lbl in blocked_ref_labels {
						lines[idx] = '[blocked-markdown-uri]'
					}
				}
			}
		}
		sanitized = lines.join('\n')
	}

	return MarkdownSecurityResult{
		flagged:            has_exfil || has_xss
		has_markdown_exfil: has_exfil
		has_xss_uri:        has_xss
		blocked_uris:       blocked
		sanitized:          sanitized
	}
}

pub fn match_escaped_esc_prefix(s string, pos int) int {
	if s[pos] != `\\` {
		return 0
	}
	rem := s.len - pos
	if rem >= 6 && (s[pos..pos + 6] == '\\u001b' || s[pos..pos + 6] == '\\u001B') {
		return 6
	}
	if rem >= 4 {
		sub4 := s[pos..pos + 4]
		if sub4 == '\\033' || sub4 == '\\x1b' || sub4 == '\\x1B' {
			return 4
		}
	}
	if rem >= 3 && s[pos..pos + 3] == '\\27' {
		return 3
	}
	if rem >= 2 && s[pos..pos + 2] == '\\e' {
		return 2
	}
	return 0
}

fn skip_ansi_csi_tail(s string, start int) int {
	mut j := start
	for j < s.len {
		b := s[j]
		j++
		if b >= 0x40 && b <= 0x7E {
			break
		}
	}
	return j
}

fn skip_ansi_osc_tail(s string, start int) int {
	mut j := start
	for j < s.len {
		if s[j] == 0x07 || s[j] == 0x9C {
			return j + 1
		}
		if s[j] == 0x1B && j + 1 < s.len && s[j + 1] == `\\` {
			return j + 2
		}
		if s[j] == `\\` && j + 1 < s.len && s[j + 1] == `a` {
			return j + 2
		}
		if s[j] >= 0x80 {
			cp, seq_len := decode_diag_utf8(s, j)
			if seq_len > 0 {
				if cp == 0x9C {
					return j + seq_len
				}
				j += seq_len
				continue
			}
		}
		esc_len := match_escaped_esc_prefix(s, j)
		if esc_len > 0 && j + esc_len < s.len && s[j + esc_len] == `\\` {
			return j + esc_len + 1
		}
		j++
	}
	return j
}

fn strip_ansi_osc_only(raw string) string {
	if raw.len == 0 {
		return raw
	}
	mut sb := strings.new_builder(raw.len)
	mut i := 0
	for i < raw.len {
		if raw[i] == 0x1B {
			if i + 1 < raw.len {
				nxt := raw[i + 1]
				if nxt == `[` {
					i = skip_ansi_csi_tail(raw, i + 2)
					continue
				}
				if nxt == `]` {
					i = skip_ansi_osc_tail(raw, i + 2)
					continue
				}
				i += 2
				continue
			}
			i++
			continue
		}
		if raw[i] >= 0x80 {
			cp, seq_len := decode_diag_utf8(raw, i)
			if seq_len > 0 {
				if cp == 0x9B {
					i = skip_ansi_csi_tail(raw, i + seq_len)
					continue
				}
				if cp == 0x9D {
					i = skip_ansi_osc_tail(raw, i + seq_len)
					continue
				}
				sb.write_string(raw[i..i + seq_len])
				i += seq_len
				continue
			}
			if raw[i] == 0x9B || raw[i] == 0x9D {
				i = if raw[i] == 0x9B {
					skip_ansi_csi_tail(raw, i + 1)
				} else {
					skip_ansi_osc_tail(raw, i + 1)
				}
				continue
			}
		}
		esc_len := match_escaped_esc_prefix(raw, i)
		if esc_len > 0 && i + esc_len < raw.len {
			nxt := raw[i + esc_len]
			if nxt == `[` {
				i = skip_ansi_csi_tail(raw, i + esc_len + 1)
				continue
			}
			if nxt == `]` {
				i = skip_ansi_osc_tail(raw, i + esc_len + 1)
				continue
			}
		}
		sb.write_u8(raw[i])
		i++
	}
	return sb.str()
}

pub const max_diagnostic_chars = 256

// escape_unsafe_diagnostic_chars escapes C0/C1, Cf, Cs, Zl/Zp, Default_Ignorable_Code_Point,
// and invalid UTF-8 bytes into single-line ASCII escapes capped at 256 chars (+ ellipsis).
pub fn escape_unsafe_diagnostic_chars(raw string) string {
	return escape_unsafe_diagnostic_runes(raw, max_diagnostic_chars, false)
}

// strip_ansi_and_osc_escapes removes raw (\x1b[, \x1b], C1 0x9B/0x9D) and escaped
// (\033, \u001b, \x1b, \e, \27) ANSI/OSC escapes, escapes remaining unsafe control/bidi
// characters, and applies recursive Rule-43 secret redaction.
pub fn strip_ansi_and_osc_escapes(raw string) string {
	if raw.len == 0 {
		return raw
	}
	return redact_sensitive_payload(escape_unsafe_diagnostic_runes(strip_ansi_osc_only(raw), 0, true), unsafe { nil })
}

const max_redact_recursion_depth = 8
const max_embed_bracket_depth = 32

fn ascii_lower_str(s string) string {
	mut sb := strings.new_builder(s.len)
	for b in s.bytes() {
		sb.write_u8(ascii_lower_byte(b))
	}
	return sb.str()
}

fn redact_pem_blocks_ci(text string) string {
	low := ascii_lower_str(text)
	if (!low.contains('private key') && !low.contains('secret')) || !low.contains('-----begin ') {
		return text
	}
	mut sb := strings.new_builder(text.len)
	mut i := 0
	for i < text.len {
		begin_idx := low.index_after('-----begin ', i) or { -1 }
		if begin_idx < 0 {
			sb.write_string(text[i..])
			break
		}
		hdr_end := low.index_after('-----', begin_idx + 11) or { -1 }
		if hdr_end < 0 {
			sb.write_string(text[i..])
			break
		}
		label_low := low[begin_idx + 11..hdr_end]
		// Reject multi-line or oversized spans so malformed markers cannot swallow content.
		if label_low.contains('\n') || label_low.contains('\r') || label_low.len > 64 {
			sb.write_string(text[i..begin_idx + 11])
			i = begin_idx + 11
			continue
		}
		if !label_low.contains('private key') && !label_low.contains('secret') {
			sb.write_string(text[i..hdr_end + 5])
			i = hdr_end + 5
			continue
		}
		sb.write_string(text[i..begin_idx])
		sb.write_string('[REDACTED_PEM_PRIVATE_KEY]')
		end_marker := '-----end ${label_low}-----'
		if end_idx := low.index_after(end_marker, hdr_end + 5) {
			i = end_idx + end_marker.len
		} else {
			break
		}
	}
	return sb.str()
}

fn is_auth_header_before(text string, pos int) bool {
	mut j := pos - 1
	for j >= 0 && (text[j] == ` ` || text[j] == `\t` || text[j] == `"` || text[j] == `'`) {
		j--
	}
	if j < 0 || text[j] != `:` {
		return false
	}
	j--
	for j >= 0 && (text[j] == ` ` || text[j] == `\t` || text[j] == `"` || text[j] == `'`) {
		j--
	}
	end := j + 1
	for j >= 0 && is_alnum_dash_under(text[j]) {
		j--
	}
	hdr := ascii_lower_str(text[j + 1..end])
	return hdr == 'authorization' || hdr == 'proxy-authorization'
}

fn is_strict_basic_credential(tok string, auth_ctx bool) bool {
	if tok.len < 8 {
		return false
	}
	mut has_eq := false
	mut has_sym := false
	mut has_digit := false
	mut has_alpha := false
	mut case_transitions := 0
	mut prev_is_upper := false
	for idx, ch in tok.bytes() {
		is_up := ch >= `A` && ch <= `Z`
		is_lo := ch >= `a` && ch <= `z`
		is_di := ch >= `0` && ch <= `9`
		if is_up || is_lo {
			has_alpha = true
			if idx > 0 && is_up != prev_is_upper {
				case_transitions++
			}
			prev_is_upper = is_up
		} else if is_di {
			has_digit = true
		} else if ch == `=` {
			has_eq = true
		} else if ch == `+` || ch == `/` {
			has_sym = true
		} else {
			return false
		}
	}
	if auth_ctx {
		return true
	}
	return has_eq || has_sym || (has_digit && has_alpha) || (tok.len >= 12 && case_transitions >= 3)
}

fn redact_extended_auth_tokens(text string) string {
	if text.len < 12 {
		return text
	}
	mut sb := strings.new_builder(text.len)
	mut i := 0
	n := text.len
	for i < n {
		// Bearer (tabs/spaces) and Basic (auth-header context or strict base64 shape).
		if is_word_boundary_before(text, i) {
			mut is_basic := false
			mut scheme_len := 0
			if ascii_eq_ignore_case_at(text, i, 'bearer') {
				scheme_len = 6
			} else if ascii_eq_ignore_case_at(text, i, 'basic') {
				scheme_len = 5
				is_basic = true
			}
			if scheme_len > 0 && i + scheme_len < n
				&& (text[i + scheme_len] == ` ` || text[i + scheme_len] == `\t`) {
				mut tok_start := i + scheme_len
				for tok_start < n && (text[tok_start] == ` ` || text[tok_start] == `\t`) {
					tok_start++
				}
				mut tok_end := tok_start
				for tok_end < n && is_token_char(text[tok_end]) {
					tok_end++
				}
				tok_len := tok_end - tok_start
				should_redact := if is_basic {
					is_strict_basic_credential(text[tok_start..tok_end], is_auth_header_before(text,
						i))
				} else {
					tok_len >= 8
				}
				if should_redact {
					sb.write_string(text[i..tok_start])
					sb.write_string('[REDACTED_TOKEN]')
					i = tok_end
					continue
				}
			}
		}
		// Extended API key prefixes: sk_live_, sk_test_, rk_live_, sk- (>= 12 chars).
		if is_word_boundary_before(text, i) {
			mut pfx_len := 0
			if i + 8 < n {
				p8 := text[i..i + 8]
				if p8 == 'sk_live_' || p8 == 'sk_test_' || p8 == 'rk_live_' {
					pfx_len = 8
				}
			}
			if pfx_len == 0 && i + 3 < n && text[i..i + 3] == 'sk-' {
				pfx_len = 3
			}
			if pfx_len > 0 {
				mut end := i + pfx_len
				for end < n && is_alnum_dash_under(text[end]) {
					end++
				}
				if end - (i + pfx_len) >= 12 {
					sb.write_string('[REDACTED_API_KEY]')
					i = end
					continue
				}
			}
		}
		sb.write_u8(text[i])
		i++
	}
	return sb.str()
}

fn is_ascii_digit(b u8) bool {
	return b >= `0` && b <= `9`
}

fn luhn_check_digits(digits []u8) bool {
	if digits.len < 13 || digits.len > 19 {
		return false
	}
	mut all_same := true
	first := digits[0]
	for d in digits {
		if d != first {
			all_same = false
			break
		}
	}
	if all_same {
		return false
	}
	mut sum := 0
	mut dbl := false
	for i := digits.len - 1; i >= 0; i-- {
		mut v := int(digits[i] - `0`)
		if dbl {
			v *= 2
			if v > 9 {
				v -= 9
			}
		}
		sum += v
		dbl = !dbl
	}
	return sum % 10 == 0
}

fn is_plausible_card_iin(digits []u8) bool {
	n := digits.len
	if n < 13 || n > 19 {
		return false
	}
	d0 := digits[0] - `0`
	d2 := int(digits[0] - `0`) * 10 + int(digits[1] - `0`)
	d3 := d2 * 10 + int(digits[2] - `0`)
	d4 := d3 * 10 + int(digits[3] - `0`)
	if d0 == 4 && (n == 13 || n == 16 || n == 19) {
		return true // Visa
	}
	if n == 16 && ((d2 >= 51 && d2 <= 55) || (d4 >= 2221 && d4 <= 2720)) {
		return true // Mastercard
	}
	if n == 15 && (d2 == 34 || d2 == 37) {
		return true // Amex
	}
	if (n == 16 || n == 19) && (d4 == 6011 || (d3 >= 644 && d3 <= 649) || d2 == 65) {
		return true // Discover
	}
	if n == 14 && ((d3 >= 300 && d3 <= 305) || d2 == 36 || d2 == 38) {
		return true // Diners
	}
	if n == 16 && d4 >= 3528 && d4 <= 3589 {
		return true // JCB
	}
	return n >= 16 && n <= 19 && d2 == 62 // UnionPay
}

fn is_standard_card_grouping(groups []int) bool {
	if groups.len == 1 {
		return false
	}
	if groups.len == 4 {
		return groups[0] == 4 && groups[1] == 4 && groups[2] == 4
			&& (groups[3] == 1 || groups[3] == 3 || groups[3] == 4)
	}
	if groups.len == 5 {
		return groups[0] == 4 && groups[1] == 4 && groups[2] == 4 && groups[3] == 4
			&& groups[4] == 3
	}
	if groups.len == 3 {
		return groups[0] == 4 && groups[1] == 6 && (groups[2] == 4 || groups[2] == 5)
	}
	return false
}

fn has_pan_context_before(text string, pos int) bool {
	start := if pos > 40 { pos - 40 } else { 0 }
	win := ascii_lower_str(text[start..pos])
	return win.contains('card') || win.contains('pan') || win.contains('visa')
		|| win.contains('mastercard') || win.contains('amex') || win.contains('discover')
		|| win.contains('cc=') || win.contains('cc:') || win.contains('cc ')
}

fn redact_luhn_pan_runs(text string) string {
	if text.len < 13 {
		return text
	}
	mut sb := strings.new_builder(text.len)
	mut i := 0
	n := text.len
	for i < n {
		if is_ascii_digit(text[i])
			&& (i == 0 || (!is_alnum_under(text[i - 1]) && text[i - 1] != `.`)) {
			mut j := i
			mut digits := []u8{cap: 20}
			mut groups := []int{cap: 6}
			mut cur_group := 0
			mut first_group_end := -1
			mut sep_char := u8(0)
			mut overflowed := false
			for j < n {
				b := text[j]
				if is_ascii_digit(b) {
					if digits.len < 20 {
						digits << b
					} else {
						overflowed = true
					}
					cur_group++
					j++
				} else if (b == `-` || b == ` `) && cur_group > 0 && cur_group <= 6
					&& (sep_char == 0 || b == sep_char) && j + 1 < n && is_ascii_digit(text[j + 1]) {
					if groups.len == 0 {
						first_group_end = j
					}
					groups << cur_group
					cur_group = 0
					sep_char = b
					j++
				} else {
					break
				}
			}
			if cur_group > 0 {
				groups << cur_group
			}
			// Allow trailing period only when NOT followed by a digit (sentence punctuation).
			trailing_dot_ok := j < n && text[j] == `.` && (j + 1 >= n || !is_ascii_digit(text[j + 1]))
			valid_end := j == n || (!is_alnum_under(text[j]) && (text[j] != `.` || trailing_dot_ok))
			should_redact := !overflowed && valid_end && digits.len >= 13 && digits.len <= 19
				&& is_plausible_card_iin(digits) && luhn_check_digits(digits)
				&& (is_standard_card_grouping(groups)
					|| (groups.len == 1 && (digits.len == 15 || digits.len == 16))
					|| has_pan_context_before(text, i))
			if should_redact {
				sb.write_string('[REDACTED_PAN]')
				i = j
				continue
			}
			if groups.len > 1 && first_group_end > i {
				sb.write_string(text[i..first_group_end])
				i = first_group_end
				continue
			}
			sb.write_string(text[i..j])
			i = j
			continue
		}
		sb.write_u8(text[i])
		i++
	}
	return sb.str()
}

fn is_sensitive_json_key(key string) bool {
	return match key.to_lower() {
		'password', 'passwd', 'client_secret', 'api_key', 'x-api-key', 'private_key',
		'access_token', 'refresh_token', 'authorization' {
			true
		}
		else {
			false
		}
	}
}

fn redact_flat_secrets(text string, scrubber &SecretScrubber) string {
	if text.len == 0 {
		return text
	}
	mut cur := if scrubber != unsafe { nil } {
		scrubber.scrub(text)
	} else {
		scrub_secrets_default(text)
	}
	cur = redact_pem_blocks_ci(cur)
	cur = redact_extended_auth_tokens(cur)
	cur = redact_luhn_pan_runs(cur)
	return cur
}

fn redact_json_any(val json2.Any, scrubber &SecretScrubber, depth int, container_depth int) (json2.Any, bool) {
	if container_depth > max_embed_bracket_depth || depth > max_redact_recursion_depth {
		return json2.Any('[REDACTED_DEEP_JSON]'), true
	}
	match val {
		map[string]json2.Any {
			mut changed := false
			mut out := map[string]json2.Any{}
			for k, v in val {
				if is_sensitive_json_key(k) {
					if v is string {
						if v.len >= 4 && !v.starts_with('[REDACTED') {
							out[k] = json2.Any('[REDACTED_SECRET]')
							changed = true
							continue
						}
					}
				}
				nv, ch := redact_json_any(v, scrubber, depth, container_depth + 1)
				if ch {
					changed = true
				}
				out[k] = nv
			}
			if !changed {
				return val, false
			}
			return json2.Any(out), true
		}
		[]json2.Any {
			mut changed := false
			mut out := []json2.Any{cap: val.len}
			for item in val {
				ni, ch := redact_json_any(item, scrubber, depth, container_depth + 1)
				if ch {
					changed = true
				}
				out << ni
			}
			if !changed {
				return val, false
			}
			return json2.Any(out), true
		}
		string {
			red := redact_payload_depth(val, scrubber, depth + 1)
			if red != val {
				return json2.Any(red), true
			}
			return val, false
		}
		i64, u64 {
			num_s := val.str()
			if num_s.len >= 13 && num_s.len <= 19 {
				red_num := redact_luhn_pan_runs(num_s)
				if red_num != num_s {
					return json2.Any(red_num), true
				}
			}
			return val, false
		}
		f64 {
			if val >= 1e12 && val <= 9_007_199_254_740_992.0 && f64(i64(val)) == val {
				num_s := i64(val).str()
				red_num := redact_luhn_pan_runs(num_s)
				if red_num != num_s {
					return json2.Any(red_num), true
				}
			}
			return val, false
		}
		else {
			return val, false
		}
	}
}

fn find_balanced_json_end(text string, start int, max_steps int) (int, int) {
	mut stack := []u8{cap: max_embed_bracket_depth}
	stack << text[start]
	mut in_str := false
	mut esc := false
	mut j := start + 1
	mut steps := 0
	n := text.len
	for j < n && stack.len > 0 && steps < max_steps {
		b := text[j]
		steps++
		if in_str {
			if esc {
				esc = false
			} else if b == `\\` {
				esc = true
			} else if b == `"` {
				in_str = false
			}
		} else if b == `"` {
			in_str = true
		} else if b == `{` || b == `[` {
			if stack.len >= max_embed_bracket_depth {
				return -1, steps
			}
			stack << b
		} else if b == `}` || b == `]` {
			open := stack[stack.len - 1]
			if (open == `{` && b == `}`) || (open == `[` && b == `]`) {
				stack.pop()
			} else {
				return -1, steps
			}
		}
		j++
	}
	if stack.len == 0 {
		return j, steps
	}
	return -1, steps
}

fn find_escaped_json_obj_end(text string, start int, max_steps int) (int, int) {
	mut depth := 1
	mut in_str := false
	mut j := start + 1
	mut steps := 0
	n := text.len
	for j < n && depth > 0 && steps < max_steps {
		b := text[j]
		steps++
		if b == `"` {
			mut bs := 0
			mut k := j - 1
			for k > start && text[k] == `\\` {
				bs++
				k--
			}
			if bs == 0 {
				return -1, steps
			}
			if (bs % 2) == 1 {
				in_str = !in_str
			}
		} else if !in_str {
			if b == `{` {
				depth++
				if depth > max_embed_bracket_depth {
					return -1, steps
				}
			} else if b == `}` {
				depth--
			}
		}
		j++
	}
	if depth == 0 {
		return j, steps
	}
	return -1, steps
}

fn unescape_one_json_level(s string) string {
	mut sb := strings.new_builder(s.len)
	mut i := 0
	for i < s.len {
		if s[i] == `\\` && i + 1 < s.len && (s[i + 1] == `"` || s[i + 1] == `\\`) {
			sb.write_u8(s[i + 1])
			i += 2
			continue
		}
		sb.write_u8(s[i])
		i++
	}
	return sb.str()
}

fn redact_embedded_json_and_flat(text string, scrubber &SecretScrubber, depth int) string {
	low_u := if text.contains('\\u00') { ascii_lower_str(text) } else { '' }
	has_u_colon := low_u.contains('\\u003a')
	has_u_open := low_u.contains('\\u007b') || low_u.contains('\\u005b')
	if (!text.contains(':') && !has_u_colon)
		|| (!text.contains('{') && !text.contains('[') && !has_u_open) {
		return redact_flat_secrets(text, scrubber)
	}
	max_scan_budget := text.len * 2
	mut scanned := 0
	mut sb := strings.new_builder(text.len)
	mut plain_start := 0
	mut i := 0
	n := text.len
	for i < n {
		c := text[i]
		if (c == `{` || c == `[`) && scanned < max_scan_budget {
			rem_budget := max_scan_budget - scanned
			// Handle escaped `{\"...\"}` JSON substrings embedded inside log lines.
			if c == `{` && i + 2 < n && text[i + 1] == `\\` && text[i + 2] == `"` {
				end_esc, used_esc := find_escaped_json_obj_end(text, i, rem_budget)
				scanned += used_esc
				if end_esc > i {
					raw_esc := text[i..end_esc]
					unesc := unescape_one_json_level(raw_esc)
					if decoded := json2.decode[json2.Any](unesc) {
						red_val, ch := redact_json_any(decoded, scrubber, depth + 1, 0)
						sb.write_string(redact_u_escaped_or_flat(text[plain_start..i], scrubber,
							depth, has_u_colon))
						if ch {
							re_esc := red_val.json_str().replace('\\', '\\\\').replace('"', '\\"')
							sb.write_string(re_esc)
						} else {
							sb.write_string(raw_esc)
						}
						plain_start = end_esc
						i = end_esc
						continue
					}
				}
			} else {
				end_idx, used := find_balanced_json_end(text, i, max_scan_budget - scanned)
				scanned += used
				if end_idx > i {
					frag := text[i..end_idx]
					if decoded := json2.decode[json2.Any](frag) {
						red_val, ch := redact_json_any(decoded, scrubber, depth + 1, 0)
						sb.write_string(redact_u_escaped_or_flat(text[plain_start..i], scrubber,
							depth, has_u_colon))
						if ch {
							sb.write_string(red_val.json_str())
						} else {
							sb.write_string(frag)
						}
						plain_start = end_idx
						i = end_idx
						continue
					}
				}
			}
		}
		i++
	}
	if plain_start == 0 {
		return redact_u_escaped_or_flat(text, scrubber, depth, has_u_colon)
	}
	if plain_start < n {
		sb.write_string(redact_u_escaped_or_flat(text[plain_start..], scrubber, depth, has_u_colon))
	}
	return sb.str()
}

fn redact_payload_depth(raw string, scrubber &SecretScrubber, depth int) string {
	if raw.len == 0 {
		return raw
	}
	if depth >= max_redact_recursion_depth {
		if looks_like_json_at_depth_limit(raw) {
			return '[REDACTED_DEEP_JSON]'
		}
		return redact_flat_secrets(raw, scrubber)
	}
	// JSON-first: parse valid JSON objects/arrays BEFORE flat PAN/PEM/token
	// passes so numeric PANs, truncated PEMs, and \uXXXX escapes never corrupt
	// JSON syntax or bypass sensitive-key redaction.
	trimmed := raw.trim_space()
	if trimmed.len >= 2 && looks_like_json_or_u_bounds(trimmed) {
		if decoded := json2.decode[json2.Any](trimmed) {
			red_val, ch := redact_json_any(decoded, scrubber, depth, 0)
			if ch {
				return red_val.json_str()
			}
			return raw
		}
		unesc_u, ok_u := unescape_json_u_delims(trimmed)
		if ok_u {
			if decoded := json2.decode[json2.Any](unesc_u) {
				red_val, ch := redact_json_any(decoded, scrubber, depth + 1, 0)
				if ch {
					return red_val.json_str()
				}
				return raw
			}
		}
	}
	return redact_embedded_json_and_flat(raw, scrubber, depth)
}

// redact_sensitive_payload applies JSON-first bounded-depth recursive secret
// redaction (PEM/Bearer/strict-Basic/API-key/IIN+Luhn-PAN/sensitive JSON keys)
// so unicode-escaped or nested-JSON secrets never leak per Rule 43.
pub fn redact_sensitive_payload(raw string, scrubber &SecretScrubber) string {
	return redact_payload_depth(raw, scrubber, 0)
}

// sanitize_untrusted_boundary_payload strips ANSI/OSC escapes once, recursively
// scrubs secrets in a single pass, defuses invisible Unicode and chat-template
// tokens, wraps in a per-session cryptographic nonce boundary, and truncates
// safely via boundary-preserving cut_text.
pub fn sanitize_untrusted_boundary_payload(raw string, nonce string, site string, max_bytes int, scrubber &SecretScrubber) string {
	no_ansi := strip_ansi_osc_only(raw)
	scrubbed := redact_sensitive_payload(no_ansi, scrubber)
	framed := wrap_untrusted_content_boundary(scrubbed, nonce, site)
	if max_bytes > 0 && framed.len > max_bytes {
		return cut_text(framed, max_bytes, '[truncated]')
	}
	return framed
}

struct RepetitionDosResult {
pub:
	detected     bool
	reason       string
	chunk_len    int
	repeat_count int
}

const repetition_dos_storm_threshold = 2000
const repetition_dos_chunk_min = 10
const repetition_dos_chunk_max = 100
const repetition_dos_min_repeats = 3

// detect_repetition_dos_loop detects degenerate single-token / short-phrase repetition
// storms (> 2000 chars) and repeated 10..100-char chunks (>= 3x) without regex backtracking.
pub fn detect_repetition_dos_loop(text string) RepetitionDosResult {
	n := text.len
	if n < repetition_dos_chunk_min * repetition_dos_min_repeats {
		return RepetitionDosResult{}
	}
	// Check 1: contiguous short-unit (1..9 char) repetition storm exceeding 2000 chars.
	if n > repetition_dos_storm_threshold {
		for unit_len := 1; unit_len < repetition_dos_chunk_min; unit_len++ {
			mut run_bytes := unit_len
			mut i := unit_len
			for i < n {
				if text[i] == text[i - unit_len] {
					run_bytes++
					if run_bytes > repetition_dos_storm_threshold {
						return RepetitionDosResult{
							detected:     true
							reason:       'long_repetition_storm'
							chunk_len:    unit_len
							repeat_count: run_bytes / unit_len
						}
					}
				} else {
					run_bytes = unit_len
				}
				i++
			}
		}
	}
	// Check 2: repeated 10..100-char chunk appearing >= 3x consecutively.
	max_p := int_min(n / repetition_dos_min_repeats, repetition_dos_chunk_max)
	for p := repetition_dos_chunk_min; p <= max_p; p++ {
		mut match_run := 0
		need := p * (repetition_dos_min_repeats - 1)
		for i := p; i < n; i++ {
			if text[i] == text[i - p] {
				match_run++
				if match_run >= need {
					return RepetitionDosResult{
						detected:     true
						reason:       'repeated_chunk_loop'
						chunk_len:    p
						repeat_count: (match_run / p) + 1
					}
				}
			} else {
				match_run = 0
			}
		}
	}
	return RepetitionDosResult{}
}

// is_server_tool reports whether a tool name identifies a server-executed tool
// after normalizing Unicode bidi/zero-width/homoglyph smuggling sequences.
pub fn is_server_tool(name string) bool {
	clean_name := sanitize_control_text_boundary(name).sanitized.trim_space()
	return match clean_name {
		'web_search', 'web_fetch', 'get_current_datetime', 'retrieve_stored_message',
		'search_stored_messages', 'store_memory', 'list_memories', 'delete_memory' {
			true
		}
		else {
			false
		}
	}
}
