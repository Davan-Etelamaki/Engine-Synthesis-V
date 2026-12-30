// Ordered/unordered list state, strict ASCII <ol start="..."> parsing, and
// overflow-safe bullet_indent cost guarding for web_markdown_synth.v.
module web_tools

const md_max_ol_start = 1_000_000_000

struct MdListState {
	ordered bool
	indent  string
mut:
	next_idx int
}

// parse_strict_ascii_ol_start parses <ol start="..."> using ASCII 0-9 only.
fn parse_strict_ascii_ol_start(raw string) int {
	s := raw.trim_space()
	if s.len == 0 {
		return 1
	}
	mut val := 0
	for b in s.bytes() {
		if b < `0` || b > `9` {
			return 1
		}
		d := int(b - `0`)
		if val > (md_max_ol_start - d) / 10 {
			return md_max_ol_start
		}
		val = val * 10 + d
	}
	return val
}

// guard_bullet_indent_cost charges bullet_indent_len * newline_count safely.
fn guard_bullet_indent_cost(mut meter MdCostMeter, bullet_indent_len int, newline_count int) bool {
	if meter.exhausted {
		return false
	}
	if meter.max_out_bytes < 0 || bullet_indent_len < 0 || newline_count < 0 {
		meter.exhausted = true
		return false
	}
	if bullet_indent_len == 0 || newline_count == 0 {
		return true
	}
	if bullet_indent_len > meter.max_out_bytes / newline_count {
		meter.out_bytes = meter.max_out_bytes
		meter.exhausted = true
		return false
	}
	return meter.charge_out(bullet_indent_len * newline_count)
}

fn write_indented_lines(mut w MdWriter, text string, bullet_indent string) {
	if text.len == 0 {
		return
	}
	if bullet_indent.len == 0 || !text.contains('\n') {
		w.write_visible(text)
		return
	}
	lines := text.split('\n')
	mut indent_count := 0
	for i := 1; i < lines.len; i++ {
		if !(i == lines.len - 1 && lines[i].len == 0) {
			indent_count++
		}
	}
	if w.meter != unsafe { nil }
		&& (!guard_bullet_indent_cost(mut w.meter, bullet_indent.len, indent_count)
			|| !w.meter.charge_out(text.len)) {
		return
	}
	for i, line in lines {
		if i > 0 {
			w.sb.write_u8(`\n`)
			if !(i == lines.len - 1 && line.len == 0) {
				w.sb.write_string(bullet_indent)
			}
		}
		w.sb.write_string(line)
	}
	for b in text.bytes() {
		if !is_ascii_space(b) {
			w.content_rev++
			break
		}
	}
	w.last_byte = text[text.len - 1]
	w.at_line_mid = w.last_byte != `\n`
}
