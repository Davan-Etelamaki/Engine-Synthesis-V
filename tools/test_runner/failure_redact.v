// Scope: Failure-signature normalization (stripping ephemeral durations, PIDs,
// and temp paths while preserving expected/got digits), secret/payload redaction,
// and bounded timestamped log rotation for es_test_runner.
module main

import strings

const max_redacted_line_len = 512

// normalize_failure_signature strips ephemeral durations (12.3ms, 4s), PIDs
// (pid=1234), and temp-dir paths (/tmp/...) while preserving expected/got digits.
fn normalize_failure_signature(raw string) string {
	mut lines := []string{}
	for line in raw.split_into_lines() {
		mut s := line.trim_space()
		if s.len == 0 {
			continue
		}
		s = replace_tmp_paths(s)
		s = replace_key_digits(s, 'pid=')
		s = replace_duration_tokens(s)
		lines << s
	}
	return lines.join('\n')
}

fn replace_tmp_paths(s string) string {
	mut out := strings.new_builder(s.len)
	mut i := 0
	for i < s.len {
		if i + 5 <= s.len && s[i..i + 5] == '/tmp/' {
			out.write_string('<TMP>')
			i += 5
			for i < s.len && s[i] != ` ` && s[i] != `:` && s[i] != `\t` && s[i] != `)`
				&& s[i] != `'` && s[i] != `"` {
				i++
			}
			continue
		}
		out.write_u8(s[i])
		i++
	}
	return out.str()
}

fn replace_key_digits(s string, key string) string {
	mut out := strings.new_builder(s.len)
	mut i := 0
	for i < s.len {
		if i + key.len <= s.len && s[i..i + key.len] == key {
			out.write_string(key)
			out.write_string('<PID>')
			i += key.len
			for i < s.len && s[i] >= `0` && s[i] <= `9` {
				i++
			}
			continue
		}
		out.write_u8(s[i])
		i++
	}
	return out.str()
}

fn replace_duration_tokens(s string) string {
	mut out := strings.new_builder(s.len)
	toks := s.fields()
	for ti, tok in toks {
		if ti > 0 {
			out.write_u8(` `)
		}
		if is_duration_token(tok) {
			out.write_string('<DUR>')
		} else {
			out.write_string(tok)
		}
	}
	return out.str()
}

fn is_duration_token(tok string) bool {
	mut end := tok.len
	for end > 0 && (tok[end - 1] == `,` || tok[end - 1] == `)` || tok[end - 1] == `;`) {
		end--
	}
	core := tok[..end]
	mut num_part := ''
	if core.ends_with('ms') && core.len > 2 {
		num_part = core[..core.len - 2]
	} else if core.ends_with('us') && core.len > 2 {
		num_part = core[..core.len - 2]
	} else if core.ends_with('ns') && core.len > 2 {
		num_part = core[..core.len - 2]
	} else if core.ends_with('s') && core.len > 1 {
		num_part = core[..core.len - 1]
	} else {
		return false
	}
	mut has_digit := false
	for ch in num_part.bytes() {
		if ch >= `0` && ch <= `9` {
			has_digit = true
		} else if ch != `.` {
			return false
		}
	}
	return has_digit
}

// redact_failure_output masks sensitive credential tokens and caps overly long
// payload lines so failure reports never leak secrets or raw payloads.
fn redact_failure_output(raw string) string {
	mut out := []string{}
	for line in raw.split_into_lines() {
		mut s := line
		for prefix in ['Bearer ', 'api_key=', 'API_KEY=', 'token=', 'TOKEN=', 'password=',
			'PASSWORD=', 'secret=', 'SECRET='] {
			s = mask_after_prefix(s, prefix)
		}
		if s.len > max_redacted_line_len {
			s = s[..max_redacted_line_len] + ' ...[truncated]'
		}
		out << s
	}
	return out.join('\n')
}

fn mask_after_prefix(s string, prefix string) string {
	mut out := strings.new_builder(s.len)
	mut i := 0
	for i < s.len {
		if i + prefix.len <= s.len && s[i..i + prefix.len] == prefix {
			out.write_string(prefix)
			out.write_string('<REDACTED>')
			i += prefix.len
			for i < s.len && s[i] != ` ` && s[i] != `\t` && s[i] != `"` && s[i] != `'`
				&& s[i] != `,` && s[i] != `;` {
				i++
			}
			continue
		}
		out.write_u8(s[i])
		i++
	}
	return out.str()
}
