module diffusion

import math
import strconv

// PromptSpan represents one contiguous text segment with an emphasis weight.
pub struct PromptSpan {
pub:
	text   string
	weight f32
}

// StepPromptEntry represents a change-point in a compiled per-step prompt schedule.
pub struct StepPromptEntry {
pub:
	step   int
	prompt string
}

// AttributeCutoff configures attribute spillover isolation for masked prompt tokens.
pub struct AttributeCutoff {
pub:
	targets []string
	padding string = '_'
	weight  f32    = 1.0
}

const prompt_weight_min = f32(0.05)
const prompt_weight_max = f32(4.0)
const prompt_paren_factor = f32(1.1)
const prompt_bracket_factor = f32(1.0 / 1.1)
const prompt_max_combos_cap = 256
const prompt_max_ast_depth = 16

fn clamp_prompt_weight(w f32) f32 {
	if !is_finite_f32(w) {
		panic('clamp_prompt_weight: non-finite prompt weight ${w}')
	}
	if w < prompt_weight_min {
		return prompt_weight_min
	}
	if w > prompt_weight_max {
		return prompt_weight_max
	}
	return w
}

// has_prompt_emphasis reports whether raw contains emphasis delimiters or escapes.
pub fn has_prompt_emphasis(raw string) bool {
	for i := 0; i < raw.len; i++ {
		b := raw[i]
		if b == `(` || b == `)` || b == `[` || b == `]` || b == `\\` {
			return true
		}
	}
	return false
}

fn find_matching_delim(s string, start int, open_b u8, close_b u8) int {
	mut depth := 1
	mut i := start + 1
	for i < s.len {
		b := s[i]
		if b == `\\` && i + 1 < s.len {
			i += 2
			continue
		}
		if b == open_b {
			depth++
		} else if b == close_b {
			depth--
			if depth == 0 {
				return i
			}
		}
		i++
	}
	return -1
}

// split_trailing_weight parses an unescaped top-level `:number` suffix inside parens.
// Returns (inner_text, weight, has_explicit_weight).
fn split_trailing_weight(inner string) (string, f32, bool) {
	mut colon_idx := -1
	mut paren_d := 0
	mut brack_d := 0
	mut brace_d := 0
	mut i := 0
	for i < inner.len {
		b := inner[i]
		if b == `\\` && i + 1 < inner.len {
			i += 2
			continue
		}
		match b {
			`(` { paren_d++ }
			`)` {
				if paren_d > 0 {
					paren_d--
				}
			}
			`[` { brack_d++ }
			`]` {
				if brack_d > 0 {
					brack_d--
				}
			}
			`{` { brace_d++ }
			`}` {
				if brace_d > 0 {
					brace_d--
				}
			}
			`:` {
				if paren_d == 0 && brack_d == 0 && brace_d == 0 {
					colon_idx = i
				}
			}
			else {}
		}
		i++
	}
	if colon_idx < 0 {
		return inner, f32(1.0), false
	}
	num_str := inner[colon_idx + 1..].trim_space()
	if num_str.len == 0 {
		return inner, f32(1.0), false
	}
	parsed := strconv.atof64(num_str) or { return inner, f32(1.0), false }
	if math.is_nan(parsed) || math.is_inf(parsed, 0) {
		return inner, f32(1.0), false
	}
	return inner[..colon_idx], clamp_prompt_weight(f32(parsed)), true
}

fn append_weighted_span(mut out []PromptSpan, text string, weight f32) {
	if text.len == 0 {
		return
	}
	cw := clamp_prompt_weight(weight)
	if out.len > 0 && math.abs(f64(out[out.len - 1].weight - cw)) <= 1e-6 {
		prev := out[out.len - 1]
		out[out.len - 1] = PromptSpan{
			text:   prev.text + text
			weight: prev.weight
		}
		return
	}
	out << PromptSpan{
		text:   text
		weight: cw
	}
}

fn parse_weighted_rec(s string, cur_weight f32, depth int, mut out []PromptSpan) {
	if depth > prompt_max_ast_depth {
		append_weighted_span(mut out, s, cur_weight)
		return
	}
	mut buf := []u8{}
	mut i := 0
	for i < s.len {
		b := s[i]
		if b == `\\` && i + 1 < s.len {
			next := s[i + 1]
			if next == `(` || next == `)` || next == `[` || next == `]` || next == `\\`
				|| next == `:` || next == `|` || next == `{` || next == `}` {
				buf << next
				i += 2
				continue
			}
			buf << b
			i++
			continue
		}
		if b == `(` {
			end := find_matching_delim(s, i, `(`, `)`)
			if end >= 0 {
				if buf.len > 0 {
					append_weighted_span(mut out, buf.bytestr(), cur_weight)
					buf.clear()
				}
				inner := s[i + 1..end]
				body, explicit_w, has_w := split_trailing_weight(inner)
				next_w := if has_w {
					clamp_prompt_weight(cur_weight * explicit_w)
				} else {
					clamp_prompt_weight(cur_weight * prompt_paren_factor)
				}
				parse_weighted_rec(body, next_w, depth + 1, mut out)
				i = end + 1
				continue
			}
		} else if b == `[` {
			end := find_matching_delim(s, i, `[`, `]`)
			if end >= 0 {
				if buf.len > 0 {
					append_weighted_span(mut out, buf.bytestr(), cur_weight)
					buf.clear()
				}
				inner := s[i + 1..end]
				next_w := clamp_prompt_weight(cur_weight * prompt_bracket_factor)
				parse_weighted_rec(inner, next_w, depth + 1, mut out)
				i = end + 1
				continue
			}
		}
		buf << b
		i++
	}
	if buf.len > 0 {
		append_weighted_span(mut out, buf.bytestr(), cur_weight)
	}
}

// parse_weighted_prompt parses emphasis syntax `(term:1.3)`, `((term))`, `[term]`,
// and escaped delimiters (`\(`, `\)`, `\[`, `\]`, `\\`) into clamped PromptSpan items.
pub fn parse_weighted_prompt(raw string) []PromptSpan {
	if raw.len == 0 {
		return []PromptSpan{}
	}
	if !has_prompt_emphasis(raw) {
		return [PromptSpan{
			text:   raw
			weight: f32(1.0)
		}]
	}
	mut out := []PromptSpan{}
	parse_weighted_rec(raw, f32(1.0), 0, mut out)
	return out
}

// apply_token_weights_f32 scales each token embedding row by its corresponding weight,
// optionally preserving the mean per-token L2 norm across the sequence.
pub fn apply_token_weights_f32(embeds []f32, hidden_dim int, weights []f32, preserve_mean_norm bool) ![]f32 {
	if hidden_dim <= 0 {
		return error('apply_token_weights_f32: hidden_dim must be > 0, got ${hidden_dim}')
	}
	if embeds.len % hidden_dim != 0 {
		return error('apply_token_weights_f32: embeds len ${embeds.len} not divisible by hidden_dim ${hidden_dim}')
	}
	seq_len := embeds.len / hidden_dim
	if weights.len != seq_len {
		return error('apply_token_weights_f32: weights len ${weights.len} != seq_len ${seq_len}')
	}
	if seq_len == 0 {
		return []f32{}
	}
	mut all_one := true
	for i, v in embeds {
		if !is_finite_f32(v) {
			return error('apply_token_weights_f32: non-finite embed at index ${i}')
		}
	}
	for i, w in weights {
		if !is_finite_f32(w) {
			return error('apply_token_weights_f32: non-finite weight at index ${i}')
		}
		if w != f32(1.0) {
			all_one = false
		}
	}
	if all_one {
		return embeds.clone()
	}

	mut out := []f32{len: embeds.len}
	mut orig_norm_sum := f64(0.0)
	mut new_norm_sum := f64(0.0)
	for s := 0; s < seq_len; s++ {
		off := s * hidden_dim
		w := f64(weights[s])
		mut orig_sq := f64(0.0)
		mut new_sq := f64(0.0)
		for d := 0; d < hidden_dim; d++ {
			ov := f64(embeds[off + d])
			nv := ov * w
			out[off + d] = f32(nv)
			if preserve_mean_norm {
				orig_sq += ov * ov
				new_sq += nv * nv
			}
		}
		if preserve_mean_norm {
			orig_norm_sum += math.sqrt(orig_sq)
			new_norm_sum += math.sqrt(new_sq)
		}
	}

	if preserve_mean_norm && orig_norm_sum > 0.0 && new_norm_sum > 0.0 {
		scale := orig_norm_sum / new_norm_sum
		for i := 0; i < out.len; i++ {
			val := f32(f64(out[i]) * scale)
			if !is_finite_f32(val) {
				return error('apply_token_weights_f32: non-finite normalized output at index ${i}')
			}
			out[i] = val
		}
	} else {
		for i, v in out {
			if !is_finite_f32(v) {
				return error('apply_token_weights_f32: non-finite scaled output at index ${i}')
			}
		}
	}
	return out
}

fn split_top_level_delim(s string, delim u8) []string {
	mut parts := []string{}
	mut start := 0
	mut paren_d := 0
	mut brack_d := 0
	mut brace_d := 0
	mut i := 0
	for i < s.len {
		b := s[i]
		if b == `\\` && i + 1 < s.len {
			i += 2
			continue
		}
		match b {
			`(` { paren_d++ }
			`)` {
				if paren_d > 0 {
					paren_d--
				}
			}
			`[` { brack_d++ }
			`]` {
				if brack_d > 0 {
					brack_d--
				}
			}
			`{` { brace_d++ }
			`}` {
				if brace_d > 0 {
					brace_d--
				}
			}
			else {
				if b == delim && paren_d == 0 && brack_d == 0 && brace_d == 0 {
					parts << s[start..i]
					start = i + 1
				}
			}
		}
		i++
	}
	parts << s[start..]
	return parts
}

fn parse_schedule_step_trigger(when_raw string, total_steps int) !int {
	trimmed := when_raw.trim_space()
	if trimmed.len == 0 {
		return error('compile_prompt_schedule: empty step trigger')
	}
	is_frac := trimmed.contains('.')
	if is_frac {
		v := strconv.atof64(trimmed) or {
			return error('compile_prompt_schedule: invalid fractional trigger "${trimmed}"')
		}
		if math.is_nan(v) || math.is_inf(v, 0) || v < 0.0 || v > 1.0 {
			return error('compile_prompt_schedule: fractional trigger out of [0, 1]: "${trimmed}"')
		}
		return int(math.round(v * f64(total_steps)))
	}
	iv := strconv.atoi(trimmed) or {
		return error('compile_prompt_schedule: invalid step trigger "${trimmed}"')
	}
	if iv < 0 {
		return error('compile_prompt_schedule: negative step trigger "${trimmed}"')
	}
	return iv
}

fn resolve_prompt_for_step(s string, step int, total_steps int, depth int) !string {
	if depth > prompt_max_ast_depth {
		return error('compile_prompt_schedule: nesting depth exceeded')
	}
	mut out := []u8{}
	mut i := 0
	for i < s.len {
		b := s[i]
		if b == `\\` && i + 1 < s.len {
			next := s[i + 1]
			if next == `|` || next == `:` || next == `[` || next == `]` || next == `\\` {
				out << next
				i += 2
				continue
			}
			out << b
			out << next
			i += 2
			continue
		}
		if b == `[` {
			end := find_matching_delim(s, i, `[`, `]`)
			if end >= 0 {
				inner := s[i + 1..end]
				colons := split_top_level_delim(inner, `:`)
				if colons.len == 3 {
					trigger := parse_schedule_step_trigger(colons[2], total_steps)!
					chosen := if step < trigger { colons[0] } else { colons[1] }
					resolved := resolve_prompt_for_step(chosen, step, total_steps, depth + 1)!
					out << resolved.bytes()
					i = end + 1
					continue
				} else if colons.len == 2 {
					// Support short form [:to:when] handled above; two-part [to:when] treated as empty from.
					trigger := parse_schedule_step_trigger(colons[1], total_steps)!
					chosen := if step < trigger { '' } else { colons[0] }
					resolved := resolve_prompt_for_step(chosen, step, total_steps, depth + 1)!
					out << resolved.bytes()
					i = end + 1
					continue
				}
				pipes := split_top_level_delim(inner, `|`)
				if pipes.len >= 2 {
					idx := step % pipes.len
					resolved := resolve_prompt_for_step(pipes[idx], step, total_steps, depth + 1)!
					out << resolved.bytes()
					i = end + 1
					continue
				}
				// Plain [term] de-emphasis syntax is preserved intact for parse_weighted_prompt.
				out << `[`
				resolved := resolve_prompt_for_step(inner, step, total_steps, depth + 1)!
				out << resolved.bytes()
				out << `]`
				i = end + 1
				continue
			}
		}
		out << b
		i++
	}
	return out.bytestr()
}

// compile_prompt_schedule evaluates step-windowed `[from:to:when]` / `[:to:when]`
// and alternating `[a|b|c]` expressions for every step in `0 .. total_steps - 1`.
pub fn compile_prompt_schedule(raw string, total_steps int) ![]string {
	if total_steps <= 0 {
		return error('compile_prompt_schedule: total_steps must be > 0, got ${total_steps}')
	}
	mut result := []string{len: total_steps}
	for s := 0; s < total_steps; s++ {
		result[s] = resolve_prompt_for_step(raw, s, total_steps, 0)!
	}
	return result
}

// compile_prompt_schedule_entries returns deduplicated change-point entries for a schedule.
pub fn compile_prompt_schedule_entries(raw string, total_steps int) ![]StepPromptEntry {
	per_step := compile_prompt_schedule(raw, total_steps)!
	mut entries := []StepPromptEntry{}
	for s, p in per_step {
		if entries.len == 0 || entries[entries.len - 1].prompt != p {
			entries << StepPromptEntry{
				step:   s
				prompt: p
			}
		}
	}
	return entries
}

fn is_ascii_ws(b u8) bool {
	return b == ` ` || b == `\t` || b == `\n` || b == `\r`
}

// split_prompt_chunks_break splits raw on standalone uppercase `BREAK` delimiters,
// trimming whitespace and dropping empty segments.
pub fn split_prompt_chunks_break(raw string) []string {
	mut chunks := []string{}
	mut start := 0
	mut i := 0
	for i < raw.len {
		if i + 5 <= raw.len && raw[i..i + 5] == 'BREAK' {
			left_ok := i == 0 || is_ascii_ws(raw[i - 1])
			right_ok := i + 5 == raw.len || is_ascii_ws(raw[i + 5])
			if left_ok && right_ok {
				seg := raw[start..i].trim_space()
				if seg.len > 0 {
					chunks << seg
				}
				i += 5
				start = i
				continue
			}
		}
		i++
	}
	tail := raw[start..].trim_space()
	if tail.len > 0 {
		chunks << tail
	}
	return chunks
}

// pad_clip_chunk_ids isolates each chunk_content_len content window with BOS, EOS,
// and PAD tokens so earlier chunks never shift positions of later chunks.
pub fn pad_clip_chunk_ids(ids []int, chunk_content_len int, bos_id int, eos_id int, pad_id int) []int {
	if chunk_content_len <= 0 {
		panic('pad_clip_chunk_ids: chunk_content_len must be > 0, got ${chunk_content_len}')
	}
	cap_len := chunk_content_len
	block_len := cap_len + 2
	if ids.len == 0 {
		mut out := []int{len: block_len, init: pad_id}
		out[0] = bos_id
		out[1] = eos_id
		return out
	}
	num_chunks := (ids.len + cap_len - 1) / cap_len
	mut out := []int{len: num_chunks * block_len, init: pad_id}
	for c := 0; c < num_chunks; c++ {
		src_start := c * cap_len
		mut src_end := src_start + cap_len
		if src_end > ids.len {
			src_end = ids.len
		}
		dst_off := c * block_len
		out[dst_off] = bos_id
		for j := src_start; j < src_end; j++ {
			out[dst_off + 1 + (j - src_start)] = ids[j]
		}
		out[dst_off + 1 + (src_end - src_start)] = eos_id
	}
	return out
}

// pad_clip_chunks_break_ids pads each BREAK-delimited token chunk independently.
pub fn pad_clip_chunks_break_ids(chunks [][]int, chunk_content_len int, bos_id int, eos_id int, pad_id int) []int {
	if chunks.len == 0 {
		return pad_clip_chunk_ids([]int{}, chunk_content_len, bos_id, eos_id, pad_id)
	}
	mut out := []int{}
	for ch in chunks {
		out << pad_clip_chunk_ids(ch, chunk_content_len, bos_id, eos_id, pad_id)
	}
	return out
}

// build_cutoff_token_mask marks token strings matching any configured target term.
pub fn build_cutoff_token_mask(tokens []string, cutoff &AttributeCutoff) []bool {
	mut mask := []bool{len: tokens.len}
	if cutoff == unsafe { nil } || cutoff.targets.len == 0 {
		return mask
	}
	mut norm_targets := []string{cap: cutoff.targets.len}
	for t in cutoff.targets {
		nt := t.trim_space().to_lower()
		if nt.len > 0 {
			norm_targets << nt
		}
	}
	for i, tok in tokens {
		nt := tok.trim_space().to_lower()
		for tgt in norm_targets {
			if nt == tgt {
				mask[i] = true
				break
			}
		}
	}
	return mask
}

// apply_attribute_cutoff_f32 attenuates attribute spillover strictly on masked token rows
// toward target_ref while keeping unmasked rows bit-exact.
pub fn apply_attribute_cutoff_f32(embeds []f32, hidden_dim int, token_mask []bool, target_ref []f32, strength f32) ![]f32 {
	if hidden_dim <= 0 {
		return error('apply_attribute_cutoff_f32: hidden_dim must be > 0, got ${hidden_dim}')
	}
	if embeds.len % hidden_dim != 0 {
		return error('apply_attribute_cutoff_f32: embeds len ${embeds.len} not divisible by hidden_dim ${hidden_dim}')
	}
	seq_len := embeds.len / hidden_dim
	if token_mask.len != seq_len {
		return error('apply_attribute_cutoff_f32: token_mask len ${token_mask.len} != seq_len ${seq_len}')
	}
	if !is_finite_f32(strength) || strength < 0.0 || strength > 1.0 {
		return error('apply_attribute_cutoff_f32: strength must be finite in [0, 1], got ${strength}')
	}
	for i, v in embeds {
		if !is_finite_f32(v) {
			return error('apply_attribute_cutoff_f32: non-finite embed at index ${i}')
		}
	}
	mut any_masked := false
	for m in token_mask {
		if m {
			any_masked = true
			break
		}
	}
	if any_masked {
		if target_ref.len != hidden_dim {
			return error('apply_attribute_cutoff_f32: target_ref len ${target_ref.len} != hidden_dim ${hidden_dim}')
		}
		for i, v in target_ref {
			if !is_finite_f32(v) {
				return error('apply_attribute_cutoff_f32: non-finite target_ref at index ${i}')
			}
		}
	}
	if strength == 0.0 || !any_masked {
		return embeds.clone()
	}
	mut out := embeds.clone()
	st := f64(strength)
	for s := 0; s < seq_len; s++ {
		if !token_mask[s] {
			continue
		}
		off := s * hidden_dim
		for d := 0; d < hidden_dim; d++ {
			ov := f64(embeds[off + d])
			rv := f64(target_ref[d])
			nv := f32(ov + st * (rv - ov))
			if !is_finite_f32(nv) {
				return error('apply_attribute_cutoff_f32: non-finite output at (${s}, ${d})')
			}
			out[off + d] = nv
		}
	}
	return out
}

struct ChoiceNode {
	is_choice bool
	literal   string
	branches  [][]ChoiceNode
}

fn parse_choice_seq(s string, depth int, stop_at_close bool) !([]ChoiceNode, int) {
	if depth > prompt_max_ast_depth {
		return error('expand_prompt_choices: nesting depth exceeded max ${prompt_max_ast_depth}')
	}
	mut nodes := []ChoiceNode{}
	mut lit := []u8{}
	mut i := 0
	for i < s.len {
		b := s[i]
		if b == `\\` && i + 1 < s.len {
			next := s[i + 1]
			if next == `{` || next == `}` || next == `|` || next == `\\` {
				lit << next
				i += 2
				continue
			}
			lit << b
			lit << next
			i += 2
			continue
		}
		if b == `{` {
			if lit.len > 0 {
				nodes << ChoiceNode{
					literal: lit.bytestr()
				}
				lit.clear()
			}
			end := find_matching_delim(s, i, `{`, `}`)
			if end < 0 {
				return error('expand_prompt_choices: unmatched "{" at byte ${i}')
			}
			inner := s[i + 1..end]
			raw_opts := split_top_level_delim(inner, `|`)
			mut branches := [][]ChoiceNode{cap: raw_opts.len}
			for opt in raw_opts {
				seq, _ := parse_choice_seq(opt, depth + 1, false)!
				branches << seq
			}
			nodes << ChoiceNode{
				is_choice: true
				branches:  branches
			}
			i = end + 1
			continue
		}
		if b == `}` && !stop_at_close {
			return error('expand_prompt_choices: unmatched "}" at byte ${i}')
		}
		lit << b
		i++
	}
	if lit.len > 0 {
		nodes << ChoiceNode{
			literal: lit.bytestr()
		}
	}
	return nodes, i
}

fn count_choice_combos(nodes []ChoiceNode, cap int) !int {
	mut total := i64(1)
	for node in nodes {
		if !node.is_choice {
			continue
		}
		mut branch_sum := i64(0)
		for br in node.branches {
			bc := count_choice_combos(br, cap)!
			branch_sum += i64(bc)
			if branch_sum > i64(cap) {
				return error('expand_prompt_choices: combination count exceeds max_combos (${cap})')
			}
		}
		if branch_sum == 0 {
			return 0
		}
		if total > i64(cap) / branch_sum {
			return error('expand_prompt_choices: combination count exceeds max_combos (${cap})')
		}
		total *= branch_sum
	}
	return int(total)
}

fn expand_choice_nodes(nodes []ChoiceNode) []string {
	mut acc := ['']
	for node in nodes {
		if !node.is_choice {
			for k := 0; k < acc.len; k++ {
				acc[k] += node.literal
			}
			continue
		}
		mut branch_vals := []string{}
		for br in node.branches {
			branch_vals << expand_choice_nodes(br)
		}
		mut next := []string{cap: acc.len * branch_vals.len}
		for prefix in acc {
			for suffix in branch_vals {
				next << prefix + suffix
			}
		}
		acc = next.clone()
	}
	return acc
}

fn ps_splitmix64_next(state u64) (u64, u64) {
	next_state := state + u64(0x9e3779b97f4a7c15)
	mut z := next_state
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return next_state, z ^ (z >> 31)
}

// expand_prompt_choices expands nested `{a|{b|c}}` combinatorial prompts with
// deterministic seed-keyed ordering and a strict hard cap (`max_combos <= 256`).
pub fn expand_prompt_choices(raw string, seed i64, max_combos int) ![]string {
	if max_combos <= 0 || max_combos > prompt_max_combos_cap {
		return error('expand_prompt_choices: max_combos must be in [1, ${prompt_max_combos_cap}], got ${max_combos}')
	}
	nodes, _ := parse_choice_seq(raw, 0, false)!
	total := count_choice_combos(nodes, max_combos)!
	if total == 0 {
		return []string{}
	}
	mut combos := expand_choice_nodes(nodes)
	if combos.len > 1 {
		mut rng := u64(seed)
		for i := combos.len - 1; i > 0; i-- {
			next_rng, rv := ps_splitmix64_next(rng)
			rng = next_rng
			j := int(rv % u64(i + 1))
			tmp := combos[i]
			combos[i] = combos[j]
			combos[j] = tmp
		}
	}
	return combos
}
