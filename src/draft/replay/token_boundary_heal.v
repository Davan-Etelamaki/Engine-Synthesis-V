// Bounded alternate-split lookup for exact-recall misses caused by trailing
// whitespace or punctuation boundary merges during BPE tokenization.
// Verifies exact UTF-8 byte-prefix equality before accepting any healed match.
module replay

pub const max_boundary_probes = 4

const boundary_scan_max_tokens = 4096
const boundary_tail_max_tokens = 16

pub struct BoundaryTokenizer {
pub:
	has_hooks  bool
	decode_tok fn (u32) string   = unsafe { nil }
	encode_str fn (string) []u32 = unsafe { nil }
}

pub struct BoundaryHealResult {
pub:
	matched        bool
	match_pos      int
	matched_tokens int
	probes_used    int
	healed_bytes   string
	continuation   []u32
	reason         string
}

struct BoundaryProbe {
	tokens          []u32
	is_prefix_merge bool
}

fn is_boundary_merge_char(b u8) bool {
	return b == ` ` || b == `\t` || b == `\n` || b == `\r` || b == `:` || b == `;`
		|| b == `,` || b == `.` || b == `=` || b == `(` || b == `)` || b == `[`
		|| b == `]` || b == `{` || b == `}` || b == `"` || b == `'` || b == `-`
		|| b == `_` || b == `/`
}

fn trim_trailing_boundary_bytes(s string) string {
	mut end := s.len
	for end > 0 && is_boundary_merge_char(s[end - 1]) {
		end--
	}
	return s[..end]
}

fn decode_token_span(tokens []u32, decode_tok fn (u32) string) string {
	mut out := ''
	for tok in tokens {
		out += decode_tok(tok)
	}
	return out
}

fn tokens_eq_exact(a []u32, b []u32) bool {
	if a.len != b.len {
		return false
	}
	for i := 0; i < a.len; i++ {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

fn append_unique_probe(mut probes []BoundaryProbe, cand []u32, is_prefix_merge bool) {
	if probes.len >= max_boundary_probes || cand.len == 0 {
		return
	}
	for p in probes {
		if p.is_prefix_merge == is_prefix_merge && tokens_eq_exact(p.tokens, cand) {
			return
		}
	}
	probes << BoundaryProbe{
		tokens:          cand
		is_prefix_merge: is_prefix_merge
	}
}

fn build_boundary_probes(q_tail []u32, q_tail_str string, tok BoundaryTokenizer) []BoundaryProbe {
	mut probes := []BoundaryProbe{cap: max_boundary_probes}
	// 1. Re-encode full tail string (heals multi-token BPE re-merges).
	reenc := tok.encode_str(q_tail_str)
	if reenc.len > 0 && !tokens_eq_exact(reenc, q_tail) {
		append_unique_probe(mut probes, reenc, false)
	}
	// 2. Re-encode only the last 2 tokens while keeping earlier tokens fixed.
	if q_tail.len >= 2 {
		pair_str := decode_token_span(q_tail[q_tail.len - 2..], tok.decode_tok)
		pair_reenc := tok.encode_str(pair_str)
		if pair_reenc.len > 0 {
			mut merged := []u32{cap: q_tail.len - 2 + pair_reenc.len}
			merged << q_tail[..q_tail.len - 2]
			merged << pair_reenc
			if !tokens_eq_exact(merged, q_tail) {
				append_unique_probe(mut probes, merged, false)
			}
		}
	}
	// 3. Prefix anchor with trailing boundary bytes stripped (heals "key"+" " vs "key"+" val").
	prefix_str := trim_trailing_boundary_bytes(q_tail_str)
	if prefix_str.len > 0 && prefix_str.len < q_tail_str.len {
		pref_toks := tok.encode_str(prefix_str)
		if pref_toks.len > 0 {
			append_unique_probe(mut probes, pref_toks, true)
		}
	}
	// 4. Raw prefix dropping the trailing boundary token directly.
	if q_tail.len >= 2 {
		append_unique_probe(mut probes, q_tail[..q_tail.len - 1].clone(), true)
	}
	return probes
}

fn verify_healed_utf8_prefix(corpus []u32, hit_start int, hit_end int, q_tail_str string, is_prefix_merge bool, decode_tok fn (u32) string) (bool, string) {
	if hit_start < 0 || hit_end <= hit_start || hit_end > corpus.len {
		return false, ''
	}
	if !is_prefix_merge {
		hist_str := decode_token_span(corpus[hit_start..hit_end], decode_tok)
		if hist_str == q_tail_str {
			return true, hist_str
		}
		return false, ''
	}
	if hit_end >= corpus.len {
		return false, ''
	}
	pref_hist := decode_token_span(corpus[hit_start..hit_end], decode_tok)
	if pref_hist.len >= q_tail_str.len || !q_tail_str.starts_with(pref_hist) {
		return false, ''
	}
	merged_hist := pref_hist + decode_tok(corpus[hit_end])
	if merged_hist.starts_with(q_tail_str) {
		return true, merged_hist
	}
	return false, ''
}

fn find_latest_token_match(corpus []u32, pat []u32, is_prefix_merge bool) int {
	if pat.len == 0 || corpus.len < pat.len {
		return -1
	}
	max_end := if is_prefix_merge { corpus.len - 1 } else { corpus.len }
	if max_end < pat.len {
		return -1
	}
	floor_end := if max_end - boundary_scan_max_tokens > pat.len {
		max_end - boundary_scan_max_tokens
	} else {
		pat.len
	}
	for end_pos := max_end; end_pos >= floor_end; end_pos-- {
		start_pos := end_pos - pat.len
		mut ok := true
		for i := 0; i < pat.len; i++ {
			if corpus[start_pos + i] != pat[i] {
				ok = false
				break
			}
		}
		if ok {
			return end_pos
		}
	}
	return -1
}

// heal_trailing_boundary_match performs at most max_boundary_probes (4)
// alternate-split probes when primary_match_len < min_match and the final query
// token ends with trailing whitespace or punctuation. Accepts a candidate only
// after exact UTF-8 byte-prefix equality succeeds.
pub fn heal_trailing_boundary_match(corpus []u32, query []u32, primary_match_len int, min_match int, max_draft int, tok BoundaryTokenizer) BoundaryHealResult {
	if primary_match_len >= min_match {
		return BoundaryHealResult{
			reason: 'primary_sufficient'
		}
	}
	if corpus.len == 0 || query.len == 0 || min_match <= 0 || max_draft <= 0
		|| !tok.has_hooks || tok.decode_tok == unsafe { nil } || tok.encode_str == unsafe { nil } {
		return BoundaryHealResult{
			reason: 'invalid_input'
		}
	}
	last_str := tok.decode_tok(query[query.len - 1])
	if last_str.len == 0 || !is_boundary_merge_char(last_str[last_str.len - 1]) {
		return BoundaryHealResult{
			reason: 'not_boundary_tail'
		}
	}
	mut tail_take := if query.len < min_match { query.len } else { min_match }
	if tail_take > boundary_tail_max_tokens {
		tail_take = boundary_tail_max_tokens
	}
	q_tail := query[query.len - tail_take..]
	q_tail_str := decode_token_span(q_tail, tok.decode_tok)
	if q_tail_str.len == 0 {
		return BoundaryHealResult{
			reason: 'empty_tail_decode'
		}
	}
	probes := build_boundary_probes(q_tail, q_tail_str, tok)
	mut probes_used := 0
	for probe in probes {
		if probes_used >= max_boundary_probes {
			break
		}
		probes_used++
		hit_end := find_latest_token_match(corpus, probe.tokens, probe.is_prefix_merge)
		if hit_end < 0 {
			continue
		}
		hit_start := hit_end - probe.tokens.len
		utf8_ok, healed_str := verify_healed_utf8_prefix(corpus, hit_start, hit_end, q_tail_str,
			probe.is_prefix_merge, tok.decode_tok)
		if !utf8_ok {
			continue
		}
		if hit_end >= corpus.len {
			continue
		}
		avail := corpus.len - hit_end
		take := if max_draft < avail { max_draft } else { avail }
		return BoundaryHealResult{
			matched:        true
			match_pos:      hit_end
			matched_tokens: probe.tokens.len
			probes_used:    probes_used
			healed_bytes:   healed_str
			continuation:   corpus[hit_end..hit_end + take].clone()
			reason:         if probe.is_prefix_merge { 'healed_prefix_merge' } else { 'healed_resplit' }
		}
	}
	return BoundaryHealResult{
		probes_used: probes_used
		reason:      'no_boundary_match'
	}
}
