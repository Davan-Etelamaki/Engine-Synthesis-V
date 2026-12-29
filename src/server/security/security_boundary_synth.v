module security

import contracts
import crypto.rand as crand
import os
import strings

// Security boundary synthesis primitives:
// 1. Per-session cryptographic nonce content boundary framing & collision defusal.
// 2. Invisible Unicode smuggling defusal (Tags U+E0000..U+E007F, Bidi overrides
//    including U+061C, Zero-Width chars).
// 3. Chat-template special-token splitting/neutralization in untrusted text.
// 4. Boundary-preserving, UTF-8-safe text truncation (`cut_text`).
// 5. Longest-first LRU secret scrubber (Bearer/AWS/GCP/GitHub/API/PEM + remembered).
// 6. Dangling-symlink-aware canonical path confinement (max_symlink_hops = 40).
// 7. Zero-alloc backwards in-place JSON string escaping with hard byte cap.

const content_boundary_nonce_bytes = 6
const content_boundary_open_prefix = '<<<page-content '
const content_boundary_close_prefix = '<<<end-page-content '
const default_scrubber_max_secrets = contracts.default_scrubber_max_secrets
const default_scrubber_min_secret_len = contracts.default_scrubber_min_secret_len
const max_symlink_hops = 40

const chat_template_special_tokens = [
	'<|finetune_right_pad_id|>',
	'<|start_header_id|>',
	'<|end_header_id|>',
	'<|tool_response|>',
	'<|begin_of_text|>',
	'<|end_of_text|>',
	'<|endoftext|>',
	'<|python_tag|>',
	'<|assistant|>',
	'<|tool_call|>',
	'<|im_start|>',
	'<|im_end|>',
	'<|eot_id|>',
	'<|eom_id|>',
	'<|system|>',
	'<|user|>',
	'<|end|>',
	'[/AVAILABLE_TOOLS]',
	'[AVAILABLE_TOOLS]',
	'[/TOOL_RESULTS]',
	'[TOOL_RESULTS]',
	'[TOOL_CALLS]',
	'[/INST]',
	'[INST]',
	'<</SYS>>',
	'<<SYS>>',
	'<start_of_turn>',
	'<end_of_turn>',
	'<bos>',
	'<eos>',
	'</s>',
	'<s>',
]

pub struct UntrustedDefuseResult {
pub:
	sanitized                   string
	had_invisible_unicode       bool
	had_boundary_collision      bool
	neutralized_template_tokens int
}

pub fn generate_content_boundary_nonce() string {
	hex := '0123456789abcdef'
	raw := crand.bytes(content_boundary_nonce_bytes) or {
		mut f := os.open('/dev/urandom') or {
			panic('security_boundary_synth: CSPRNG unavailable')
		}
		defer {
			f.close()
		}
		mut fallback := []u8{len: content_boundary_nonce_bytes}
		n := f.read(mut fallback) or {
			panic('security_boundary_synth: CSPRNG read failed')
		}
		if n != content_boundary_nonce_bytes {
			panic('security_boundary_synth: short CSPRNG read')
		}
		fallback
	}
	mut sb := strings.new_builder(content_boundary_nonce_bytes * 2)
	for b in raw {
		sb.write_u8(hex[b >> 4])
		sb.write_u8(hex[b & 0x0f])
	}
	return sb.str()
}

fn is_unicode_tag_rune(r rune) bool {
	return r >= 0xE0000 && r <= 0xE007F
}

fn is_bidi_override_rune(r rune) bool {
	return (r >= 0x202A && r <= 0x202E) || (r >= 0x2066 && r <= 0x2069) || r == 0x061C
		|| r == 0x200E || r == 0x200F
}

fn is_zero_width_defusal_rune(r rune) bool {
	return (r >= 0x200B && r <= 0x200D) || r == 0xFEFF || r == 0x2060 || r == 0x180E
}

fn strip_invisible_smuggling_runes(s string) (string, bool) {
	if s.len == 0 {
		return s, false
	}
	runes := s.runes()
	mut out := []rune{cap: runes.len}
	mut stripped := false
	for r in runes {
		if is_unicode_tag_rune(r) || is_bidi_override_rune(r) || is_zero_width_defusal_rune(r) {
			stripped = true
			continue
		}
		out << r
	}
	if !stripped {
		return s, false
	}
	return out.string(), true
}

fn ascii_lower_byte(b u8) u8 {
	if b >= `A` && b <= `Z` {
		return b + 32
	}
	return b
}

fn ascii_eq_ignore_case_at(s string, pos int, needle string) bool {
	if pos < 0 || pos + needle.len > s.len {
		return false
	}
	for i := 0; i < needle.len; i++ {
		if ascii_lower_byte(s[pos + i]) != ascii_lower_byte(needle[i]) {
			return false
		}
	}
	return true
}

fn neutralize_chat_template_tokens(s string) (string, int) {
	if s.len == 0 {
		return s, 0
	}
	mut sb := strings.new_builder(s.len + 16)
	mut i := 0
	mut count := 0
	for i < s.len {
		c := s[i]
		if c == `<` || c == `[` {
			mut matched_len := 0
			for tok in chat_template_special_tokens {
				if ascii_eq_ignore_case_at(s, i, tok) {
					matched_len = tok.len
					break
				}
			}
			if matched_len > 0 {
				sb.write_u8(s[i])
				sb.write_u8(` `)
				sb.write_string(s[i + 1..i + matched_len])
				i += matched_len
				count++
				continue
			}
		}
		sb.write_u8(c)
		i++
	}
	if count == 0 {
		return s, 0
	}
	return sb.str(), count
}

fn match_boundary_marker_prefix_len(s string, pos int) int {
	if pos + 3 > s.len || s[pos] != `<` || s[pos + 1] != `<` || s[pos + 2] != `<` {
		return 0
	}
	mut j := pos + 3
	for j < s.len && (s[j] == ` ` || s[j] == `\t` || s[j] == `\r` || s[j] == `\n`) {
		j++
	}
	if ascii_eq_ignore_case_at(s, j, 'end-page-content') {
		return (j + 'end-page-content'.len) - pos
	}
	if ascii_eq_ignore_case_at(s, j, 'page-content') {
		return (j + 'page-content'.len) - pos
	}
	return 0
}

fn defuse_boundary_markers_and_nonce(text string, nonce string) (string, bool) {
	if text.len == 0 {
		return text, false
	}
	mut sb := strings.new_builder(text.len)
	mut i := 0
	mut changed := false
	has_nonce := nonce.len >= 4
	for i < text.len {
		mlen := match_boundary_marker_prefix_len(text, i)
		if mlen > 0 {
			sb.write_string('[marker]')
			i += mlen
			changed = true
			continue
		}
		if has_nonce && ascii_eq_ignore_case_at(text, i, nonce) {
			sb.write_string('[nonce]')
			i += nonce.len
			changed = true
			continue
		}
		sb.write_u8(text[i])
		i++
	}
	if !changed {
		return text, false
	}
	return sb.str(), true
}

pub fn defuse_untrusted_text(raw string, nonce string) UntrustedDefuseResult {
	if raw.len == 0 {
		return UntrustedDefuseResult{}
	}
	s1, had_inv := strip_invisible_smuggling_runes(raw)
	s2, had_col := defuse_boundary_markers_and_nonce(s1, nonce)
	s3, tpl_cnt := neutralize_chat_template_tokens(s2)
	return UntrustedDefuseResult{
		sanitized:                   s3
		had_invisible_unicode:       had_inv
		had_boundary_collision:      had_col
		neutralized_template_tokens: tpl_cnt
	}
}

fn sanitize_boundary_site_label(site string) string {
	if site.len == 0 {
		return ''
	}
	clean_inv, _ := strip_invisible_smuggling_runes(site)
	mut sb := strings.new_builder(clean_inv.len)
	for b in clean_inv.bytes() {
		if b == `\r` || b == `\n` || b == `<` || b == `>` || b < 0x20 {
			continue
		}
		sb.write_u8(b)
	}
	return sb.str().trim_space()
}

fn wrap_untrusted_content_boundary(raw string, nonce string, site string) string {
	active_nonce := if nonce.len >= 4 { nonce } else { generate_content_boundary_nonce() }
	defused := defuse_untrusted_text(raw, active_nonce)
	clean_site := sanitize_boundary_site_label(site)
	header := if clean_site.len > 0 {
		'${content_boundary_open_prefix}${active_nonce} site=${clean_site}>>>'
	} else {
		'${content_boundary_open_prefix}${active_nonce}>>>'
	}
	footer := '${content_boundary_close_prefix}${active_nonce}>>>'
	return '${header}\n${defused.sanitized}\n${footer}'
}

pub fn utf8_safe_floor_idx(s string, max_bytes int) int {
	if max_bytes <= 0 {
		return 0
	}
	if max_bytes >= s.len {
		return s.len
	}
	mut pos := max_bytes
	for pos > 0 && (s[pos] & 0xC0) == 0x80 {
		pos--
	}
	return pos
}

fn extract_open_boundary_nonce(line string) string {
	if !line.starts_with(content_boundary_open_prefix) {
		return ''
	}
	rest := line[content_boundary_open_prefix.len..]
	mut end := 0
	for end < rest.len {
		b := rest[end]
		if b == ` ` || b == `>` || b == `\n` || b == `\r` {
			break
		}
		end++
	}
	return rest[..end]
}

fn drop_boundary_with_hint(text string, last_open int, max_bytes int, hint string) string {
	mut drop_at := last_open
	for drop_at > 0 && (text[drop_at - 1] == `\n` || text[drop_at - 1] == `\r`) {
		drop_at--
	}
	base := text[..utf8_safe_floor_idx(text, drop_at)]
	if hint.len == 0 {
		return base[..utf8_safe_floor_idx(base, max_bytes)]
	}
	if base.len == 0 {
		return if hint.len > max_bytes { hint[..utf8_safe_floor_idx(hint, max_bytes)] } else { hint }
	}
	if base.len + 1 + hint.len <= max_bytes {
		return '${base}\n${hint}'
	}
	if hint.len >= max_bytes {
		return hint[..utf8_safe_floor_idx(hint, max_bytes)]
	}
	avail := max_bytes - hint.len - 1
	if avail <= 0 {
		return hint[..utf8_safe_floor_idx(hint, max_bytes)]
	}
	clamped_base := base[..utf8_safe_floor_idx(base, avail)]
	if clamped_base.len == 0 {
		return hint
	}
	return '${clamped_base}\n${hint}'
}

// cut_text truncates text to at most max_bytes without splitting UTF-8 codepoints
// or leaving an unclosed <<<page-content <nonce>>>> boundary open.
pub fn cut_text(text string, max_bytes int, hint string) string {
	if max_bytes <= 0 {
		return ''
	}
	if text.len <= max_bytes {
		return text
	}
	cut_pos := utf8_safe_floor_idx(text, max_bytes)
	prefix := text[..cut_pos]

	// Locate the last opening marker starting before cut_pos (even if cut_pos splits the prefix itself).
	search_end := if cut_pos + content_boundary_open_prefix.len < text.len {
		cut_pos + content_boundary_open_prefix.len
	} else {
		text.len
	}
	mut last_open := text[..search_end].last_index(content_boundary_open_prefix) or { -1 }
	for last_open >= cut_pos {
		last_open = text[..last_open].last_index(content_boundary_open_prefix) or { -1 }
	}
	if last_open >= 0 {
		// Check whether the opening marker line is complete before cut_pos.
		open_close := text.index_after('>>>', last_open + content_boundary_open_prefix.len) or { -1 }
		if open_close < 0 || open_close + 3 > cut_pos {
			// Cut landed inside the opening marker itself: drop the partial boundary.
			return drop_boundary_with_hint(text, last_open, max_bytes, hint)
		}
		open_end := open_close + 3
		nonce := extract_open_boundary_nonce(text[last_open..open_end])
		if nonce.len > 0 {
			close_tag := '${content_boundary_close_prefix}${nonce}>>>'
			// Check whether a complete closing tag already exists within text[open_end..cut_pos].
			close_pos := prefix.index_after(close_tag, open_end) or { -1 }
			if close_pos < 0 {
				// Cut landed inside an open nonce boundary (or mid-closing-tag).
				suffix := if hint.len > 0 {
					'\n${close_tag}\n${hint}'
				} else {
					'\n${close_tag}'
				}
				budget_for_body := max_bytes - suffix.len
				if budget_for_body < open_end {
					// Not enough room to keep opening + closing markers: drop whole block.
					return drop_boundary_with_hint(text, last_open, max_bytes, hint)
				}
				body_cut := utf8_safe_floor_idx(text, budget_for_body)
				return text[..body_cut] + suffix
			}
		}
	}

	// Outside any open nonce boundary.
	if hint.len > 0 && hint.len < max_bytes {
		safe_end := utf8_safe_floor_idx(text, max_bytes - hint.len)
		return text[..safe_end] + hint
	}
	return text[..cut_pos]
}

@[heap]
pub struct SecretScrubber {
	max_secrets    int = default_scrubber_max_secrets
	min_secret_len int = default_scrubber_min_secret_len
mut:
	entries []string
}

pub fn new_secret_scrubber(max_secrets int, min_secret_len int) SecretScrubber {
	ms := if max_secrets > 0 { max_secrets } else { default_scrubber_max_secrets }
	ml := if min_secret_len > 0 { min_secret_len } else { default_scrubber_min_secret_len }
	return SecretScrubber{
		max_secrets:    ms
		min_secret_len: ml
		entries:        []string{}
	}
}

pub fn (mut sc SecretScrubber) remember_secret(secret string) {
	if secret.len < sc.min_secret_len {
		return
	}
	for i, existing in sc.entries {
		if existing == secret {
			// Move to back (MRU).
			sc.entries.delete(i)
			sc.entries << secret
			return
		}
	}
	sc.entries << secret
	if sc.entries.len > sc.max_secrets {
		sc.entries.delete(0)
	}
}

fn is_token_char(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `_`
		|| b == `-` || b == `.` || b == `+` || b == `/` || b == `=` || b == `~`
}

fn is_alnum_upper(b u8) bool {
	return (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
}

fn is_alnum_dash_under(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `_`
		|| b == `-`
}

fn is_alnum_under(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `_`
}

fn is_word_boundary_before(s string, pos int) bool {
	if pos <= 0 {
		return true
	}
	return !is_alnum_under(s[pos - 1])
}

fn redact_pem_private_keys(text string) string {
	if !text.contains('PRIVATE KEY') {
		return text
	}
	mut sb := strings.new_builder(text.len)
	mut i := 0
	for i < text.len {
		begin_idx := text.index_after('-----BEGIN ', i) or { -1 }
		if begin_idx < 0 {
			sb.write_string(text[i..])
			break
		}
		header_end := text.index_after('-----', begin_idx + 11) or { -1 }
		if header_end < 0 {
			sb.write_string(text[i..])
			break
		}
		header_label := text[begin_idx + 11..header_end]
		if !header_label.contains('PRIVATE KEY') {
			sb.write_string(text[i..header_end + 5])
			i = header_end + 5
			continue
		}
		sb.write_string(text[i..begin_idx])
		sb.write_string('[REDACTED_PEM_PRIVATE_KEY]')
		end_marker := '-----END ${header_label}-----'
		if end_idx := text.index_after(end_marker, header_end + 5) {
			i = end_idx + end_marker.len
		} else {
			// Truncated PEM private key block: redact through end of text fail-closed.
			break
		}
	}
	return sb.str()
}

fn redact_structured_secret_patterns(text string) string {
	if text.len < 8 {
		return text
	}
	mut sb := strings.new_builder(text.len)
	mut i := 0
	n := text.len
	for i < n {
		// 1. Bearer <token> (case-insensitive prefix, >= 8 token chars).
		if is_word_boundary_before(text, i) && ascii_eq_ignore_case_at(text, i, 'bearer ') {
			mut tok_start := i + 7
			for tok_start < n && text[tok_start] == ` ` {
				tok_start++
			}
			mut tok_end := tok_start
			for tok_end < n && is_token_char(text[tok_end]) {
				tok_end++
			}
			if tok_end - tok_start >= 8 {
				sb.write_string(text[i..tok_start])
				sb.write_string('[REDACTED_TOKEN]')
				i = tok_end
				continue
			}
		}

		// 2. AWS access key IDs: AKIA or ASIA + 16 uppercase alphanumerics.
		if is_word_boundary_before(text, i) && i + 20 <= n
			&& (text[i..i + 4] == 'AKIA' || text[i..i + 4] == 'ASIA') {
			mut ok := true
			for k := 4; k < 20; k++ {
				if !is_alnum_upper(text[i + k]) {
					ok = false
					break
				}
			}
			if ok && (i + 20 == n || !is_alnum_under(text[i + 20])) {
				sb.write_string('[REDACTED_AWS_KEY]')
				i += 20
				continue
			}
		}

		// 3. GCP API keys: AIza + 35 [A-Za-z0-9_-].
		if is_word_boundary_before(text, i) && i + 39 <= n && text[i..i + 4] == 'AIza' {
			mut ok := true
			for k := 4; k < 39; k++ {
				if !is_alnum_dash_under(text[i + k]) {
					ok = false
					break
				}
			}
			if ok {
				mut end := i + 39
				for end < n && is_alnum_dash_under(text[end]) {
					end++
				}
				sb.write_string('[REDACTED_GCP_KEY]')
				i = end
				continue
			}
		}

		// 4. GitHub tokens: ghp_/gho_/ghu_/ghs_/ghr_ or github_pat_ + >= 20 [A-Za-z0-9_].
		if is_word_boundary_before(text, i) {
			mut gh_prefix := 0
			if i + 11 < n && text[i..i + 11] == 'github_pat_' {
				gh_prefix = 11
			} else if i + 4 < n {
				p4 := text[i..i + 4]
				if p4 == 'ghp_' || p4 == 'gho_' || p4 == 'ghu_' || p4 == 'ghs_' || p4 == 'ghr_' {
					gh_prefix = 4
				}
			}
			if gh_prefix > 0 {
				mut end := i + gh_prefix
				for end < n && is_alnum_under(text[end]) {
					end++
				}
				if end - (i + gh_prefix) >= 20 {
					sb.write_string('[REDACTED_GITHUB_TOKEN]')
					i = end
					continue
				}
			}
		}

		// 5. Generic API keys: sk- + >=16 [A-Za-z0-9_-], or xox[bpar]- + >=12 [A-Za-z0-9-].
		if is_word_boundary_before(text, i) && i + 3 < n && text[i..i + 3] == 'sk-' {
			mut end := i + 3
			for end < n && is_alnum_dash_under(text[end]) {
				end++
			}
			if end - (i + 3) >= 16 {
				sb.write_string('[REDACTED_API_KEY]')
				i = end
				continue
			}
		}
		if is_word_boundary_before(text, i) && i + 5 < n && text[i..i + 3] == 'xox'
			&& (text[i + 3] == `b` || text[i + 3] == `p` || text[i + 3] == `a`
			|| text[i + 3] == `r`) && text[i + 4] == `-` {
			mut end := i + 5
			for end < n && is_alnum_dash_under(text[end]) {
				end++
			}
			if end - (i + 5) >= 12 {
				sb.write_string('[REDACTED_API_KEY]')
				i = end
				continue
			}
		}

		sb.write_u8(text[i])
		i++
	}
	return sb.str()
}

pub fn (sc &SecretScrubber) scrub(text string) string {
	if text.len == 0 {
		return text
	}
	mut cur := redact_pem_private_keys(text)
	cur = redact_structured_secret_patterns(cur)
	if sc.entries.len == 0 {
		return cur
	}
	mut ordered := sc.entries.clone()
	ordered.sort_with_compare(fn (a &string, b &string) int {
		if a.len != b.len {
			return if a.len > b.len { -1 } else { 1 }
		}
		if *a < *b {
			return -1
		}
		if *a > *b {
			return 1
		}
		return 0
	})
	for secret in ordered {
		if secret.len >= sc.min_secret_len && cur.contains(secret) {
			cur = cur.replace(secret, '[REDACTED_SECRET]')
		}
	}
	return cur
}

fn scrub_secrets_default(text string) string {
	if text.len == 0 {
		return text
	}
	return redact_structured_secret_patterns(redact_pem_private_keys(text))
}

fn pop_canonical_segment(p string) string {
	if p.len <= 1 {
		return '/'
	}
	idx := p.last_index('/') or { return '/' }
	if idx <= 0 {
		return '/'
	}
	return p[..idx]
}

// canonical_path_dangling_aware resolves symlinks (including dangling symlinks whose
// targets do not yet exist) iteratively up to max_symlink_hops (40) before collapsing
// `.` and `..`, preventing write-through-dangling-symlink escapes.
fn canonical_path_dangling_aware(raw_path string) !string {
	if raw_path.len == 0 {
		return error('empty path')
	}
	if raw_path.contains_u8(0) {
		return error('nul byte in path')
	}
	mut cur := if raw_path.starts_with('/') {
		raw_path
	} else {
		cwd := os.getwd()
		if cwd.ends_with('/') { '${cwd}${raw_path}' } else { '${cwd}/${raw_path}' }
	}
	mut hops := 0
	for {
		parts := cur.split('/')
		mut resolved := '/'
		mut restarted := false
		for idx := 0; idx < parts.len; idx++ {
			comp := parts[idx]
			if comp.len == 0 || comp == '.' {
				continue
			}
			if comp == '..' {
				resolved = pop_canonical_segment(resolved)
				continue
			}
			cand := if resolved == '/' { '/${comp}' } else { '${resolved}/${comp}' }
			if os.is_link(cand) {
				hops++
				if hops > max_symlink_hops {
					return error('symlink hop limit exceeded (> ${max_symlink_hops})')
				}
				target := os.readlink(cand) or {
					return error('failed to read symlink: ${err.msg()}')
				}
				mut rem := []string{}
				for k := idx + 1; k < parts.len; k++ {
					if parts[k].len > 0 {
						rem << parts[k]
					}
				}
				tail := if rem.len > 0 { '/' + rem.join('/') } else { '' }
				if target.starts_with('/') {
					cur = target + tail
				} else if resolved == '/' {
					cur = '/${target}${tail}'
				} else {
					cur = '${resolved}/${target}${tail}'
				}
				restarted = true
				break
			}
			resolved = cand
		}
		if !restarted {
			return resolved
		}
	}
	return error('unreachable')
}

// confine_path_to_root canonicalizes root and candidate (resolving existing and
// dangling symlinks) and rejects any path escaping root.
pub fn confine_path_to_root(root string, candidate string) !string {
	if root.len == 0 || candidate.len == 0 {
		return error('root and candidate paths must be non-empty')
	}
	if root.contains_u8(0) || candidate.contains_u8(0) {
		return error('nul byte in path')
	}
	canon_root := canonical_path_dangling_aware(root)!
	if !os.is_dir(canon_root) {
		return error('confined root directory does not exist')
	}
	full_cand := if candidate.starts_with('/') {
		candidate
	} else if canon_root == '/' {
		'/${candidate}'
	} else {
		'${canon_root}/${candidate}'
	}
	canon_cand := canonical_path_dangling_aware(full_cand)!
	if canon_cand == canon_root || (canon_root == '/' && canon_cand.starts_with('/'))
		|| canon_cand.starts_with('${canon_root}/') {
		return canon_cand
	}
	return error('path escapes confined root')
}

fn json_escaped_byte_len(b u8) int {
	return match b {
		`"`, `\\`, 0x08, 0x0c, `\n`, `\r`, `\t` { 2 }
		else { if b < 0x20 { 6 } else { 1 } }
	}
}

// json_escape_string_inplace_between escapes raw bytes already stored in buf[0..buf.len]
// into prefix + escaped(buf) + suffix in a single backwards in-place pass.
// Computes expanded size once, enforces max_bytes fail-closed, and performs zero extra
// allocations when buf.cap >= total_len.
pub fn json_escape_string_inplace_between(mut buf []u8, prefix string, suffix string, max_bytes int) ![]u8 {
	input_len := buf.len
	mut escaped_len := 0
	for i := 0; i < input_len; i++ {
		add := json_escaped_byte_len(buf[i])
		if escaped_len > 0x7fffffff - add {
			return error('json_escape_overflow')
		}
		escaped_len += add
	}
	if prefix.len > 0x7fffffff - escaped_len {
		return error('json_escape_overflow')
	}
	mid_end := prefix.len + escaped_len
	if suffix.len > 0x7fffffff - mid_end {
		return error('json_escape_overflow')
	}
	total_len := mid_end + suffix.len
	if max_bytes > 0 && total_len > max_bytes {
		return error('json_escape_limit_exceeded')
	}
	if total_len > input_len {
		unsafe {
			buf.grow_len(total_len - input_len)
		}
	}
	hex := '0123456789abcdef'
	mut r := input_len
	mut w := mid_end
	for r > 0 {
		r--
		b := buf[r]
		match b {
			`"` {
				w -= 2
				buf[w] = `\\`
				buf[w + 1] = `"`
			}
			`\\` {
				w -= 2
				buf[w] = `\\`
				buf[w + 1] = `\\`
			}
			0x08 {
				w -= 2
				buf[w] = `\\`
				buf[w + 1] = `b`
			}
			0x0c {
				w -= 2
				buf[w] = `\\`
				buf[w + 1] = `f`
			}
			`\n` {
				w -= 2
				buf[w] = `\\`
				buf[w + 1] = `n`
			}
			`\r` {
				w -= 2
				buf[w] = `\\`
				buf[w + 1] = `r`
			}
			`\t` {
				w -= 2
				buf[w] = `\\`
				buf[w + 1] = `t`
			}
			else {
				if b < 0x20 {
					w -= 6
					buf[w] = `\\`
					buf[w + 1] = `u`
					buf[w + 2] = `0`
					buf[w + 3] = `0`
					buf[w + 4] = hex[b >> 4]
					buf[w + 5] = hex[b & 0x0f]
				} else {
					w--
					buf[w] = b
				}
			}
		}
	}
	for i := 0; i < prefix.len; i++ {
		buf[i] = prefix[i]
	}
	for i := 0; i < suffix.len; i++ {
		buf[mid_end + i] = suffix[i]
	}
	return buf
}
