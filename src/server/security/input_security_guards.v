module security

import strings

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
	flagged           bool
	has_markdown_exfil bool
	has_xss_uri       bool
	blocked_uris      []string
	sanitized         string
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
		if s[j] == 0x07 {
			return j + 1
		}
		if s[j] == 0x1B && j + 1 < s.len && s[j + 1] == `\\` {
			return j + 2
		}
		if s[j] == `\\` && j + 1 < s.len && s[j + 1] == `a` {
			return j + 2
		}
		esc_len := match_escaped_esc_prefix(s, j)
		if esc_len > 0 && j + esc_len < s.len && s[j + esc_len] == `\\` {
			return j + esc_len + 1
		}
		j++
	}
	return j
}

// strip_ansi_and_osc_escapes removes raw (\x1b[, \x1b]) and escaped (\033, \u001b,
// \x1b, \e, \27) ANSI/OSC terminal escape sequences from log and tool outputs.
pub fn strip_ansi_and_osc_escapes(raw string) string {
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
	return scrub_secrets_default(sb.str())
}

// sanitize_untrusted_boundary_payload strips ANSI/OSC escapes, scrubs secrets
// (longest-first LRU + PEM/token patterns), defuses invisible Unicode and chat-template
// tokens, wraps in a per-session cryptographic nonce boundary, and truncates safely
// via boundary-preserving cut_text.
pub fn sanitize_untrusted_boundary_payload(raw string, nonce string, site string, max_bytes int, scrubber &SecretScrubber) string {
	no_ansi := strip_ansi_and_osc_escapes(raw)
	scrubbed := scrubber.scrub(no_ansi)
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
