// Scope: StreamParser handling of stray closing think tags across chunk boundaries and markdown.
// Targets: StreamParser think-tag stripping outside think mode and preservation in fences/backticks.
// Invariants: stray tags stripped mid-stream while code examples and direct tool transitions stay intact.
module parser

fn collect_content_and_reasoning(mut p StreamParser, chunks []string) (string, string) {
	mut content := ''
	mut reasoning := ''
	for ch in chunks {
		for d in p.feed(ch) {
			content += d.content
			reasoning += d.reasoning
		}
	}
	for d in p.flush() {
		content += d.content
		reasoning += d.reasoning
	}
	return content, reasoning
}

fn test_stray_close_think_stripped_outside_in_think() {
	mut p := StreamParser{}
	c, r := collect_content_and_reasoning(mut p, ['</think>\nHello world'])
	assert c == 'Hello world'
	assert r == ''
	assert !c.contains('</think>')
}

fn test_stray_close_think_stripped_mid_content_and_split_chunks() {
	mut p := StreamParser{}
	c, r := collect_content_and_reasoning(mut p, ['Alpha ', '</th', 'ink>\n\nBeta'])
	assert c == 'Alpha Beta'
	assert r == ''
	assert !c.contains('</think>')
}

fn test_close_think_preserved_inside_code_fence() {
	mut p := StreamParser{}
	c, r := collect_content_and_reasoning(mut p, ['```xml\n</think>\n```\nDone'])
	assert c == '```xml\n</think>\n```\nDone'
	assert r == ''
}

fn test_close_think_preserved_inside_inline_backticks() {
	mut p := StreamParser{}
	c, r := collect_content_and_reasoning(mut p, ['Use `</think>` to end reasoning.'])
	assert c == 'Use `</think>` to end reasoning.'
	assert r == ''
}

fn test_close_think_to_tool_call_without_newline() {
	mut p := StreamParser{}
	mut content := ''
	mut reasoning := ''
	mut calls := []ParsedToolCall{}
	chunks := ['<think>check weather</think><tool_call>{"name":"get_weather","arguments":{"city":"NYC"}}</tool_call>']
	for ch in chunks {
		for d in p.feed(ch) {
			content += d.content
			reasoning += d.reasoning
			if tc := d.tool_call {
				calls << tc
			}
		}
	}
	for d in p.flush() {
		content += d.content
		reasoning += d.reasoning
		if tc := d.tool_call {
			calls << tc
		}
	}
	assert reasoning == 'check weather'
	assert content == ''
	assert !content.contains('</think>')
	assert calls.len == 1
	assert calls[0].name == 'get_weather'
}

fn collect_error_codes(mut p StreamParser, chunks []string) []string {
	mut errs := []string{}
	for ch in chunks {
		for d in p.feed(ch) {
			if d.error_code.len > 0 {
				errs << d.error_code
			}
		}
	}
	for d in p.flush() {
		if d.error_code.len > 0 {
			errs << d.error_code
		}
	}
	return errs
}

fn test_prose_and_thinking_repetition_detector_positive_and_negative() {
	// Positive 1: ordinary multi-paragraph prose emits zero repetition errors.
	mut p_ok := StreamParser{}
	ok_errs := collect_error_codes(mut p_ok, [
		'First paragraph discusses architecture and memory bounds in clean detail.\n\n',
		'Second paragraph explains tokenizer caching and grammar mask invariants.\n\n',
		'Third paragraph verifies circuit breaker isolation across failure modes.\n\n',
	])
	assert ok_errs.len == 0

	// Positive 2: templated suffix repeated 3x (< 4x text threshold) does not trip.
	mut p_sfx := StreamParser{}
	sfx := 'See docs/ARCHITECTURE_STANDARD.md for details. '
	sfx_errs := collect_error_codes(mut p_sfx, [sfx.repeat(3)])
	assert sfx_errs.len == 0

	// Positive 3: thinking repeating a paragraph or periodic phrase 7x (<= 7x threshold) does not trip.
	mut p_th_ok := StreamParser{}
	th_para := 'Checking the boundary invariant for step execution carefully.'
	th_para_7 := '<think>' + (th_para + '\n\n').repeat(7) + '</think>Final answer.'
	assert collect_error_codes(mut p_th_ok, [th_para_7]).len == 0

	mut p_th_tail_ok := StreamParser{}
	th_phrase := 'Re-verifying the candidate token transition table now. '
	th_tail_7 := '<think>' + th_phrase.repeat(7) + '</think>Done.'
	assert collect_error_codes(mut p_th_tail_ok, [th_tail_7]).len == 0

	// Negative 1: runaway prose paragraph loop with casing/whitespace drift triggers repeated_block.
	mut p_blk := StreamParser{}
	blk_errs := collect_error_codes(mut p_blk, [
		'This paragraph keeps repeating verbatim over and over again.\n\n',
		'this  paragraph\tkeeps repeating verbatim over and over again.\n\n',
		'THIS PARAGRAPH KEEPS REPEATING VERBATIM OVER AND OVER AGAIN.\n\n',
		'This paragraph keeps repeating verbatim over and over again.\n\n',
	])
	assert blk_errs.any(it == 'content_repetition_loop:repeated_block')

	// Negative 2: run-on prose periodic tail loop triggers repeated_tail mid-stream (> 256 chars).
	mut p_tail := StreamParser{}
	loop_phrase := 'The quick brown fox jumps over the lazy dog again. '
	tail_errs := collect_error_codes(mut p_tail, [loop_phrase.repeat(8)])
	assert tail_errs.any(it == 'content_repetition_loop:repeated_tail')

	// Negative 3: runaway thinking paragraph loop (8x) triggers thinking_repetition_loop:repeated_block.
	mut p_th_blk := StreamParser{}
	th_blk_errs := collect_error_codes(mut p_th_blk, [
		'<think>' + (th_para + '\n\n').repeat(8) + '</think>',
	])
	assert th_blk_errs.any(it == 'thinking_repetition_loop:repeated_block')

	// Negative 4: runaway thinking periodic tail loop (8x) triggers thinking_repetition_loop:repeated_tail.
	mut p_th_tail := StreamParser{}
	th_tail_errs := collect_error_codes(mut p_th_tail, [
		'<think>' + th_phrase.repeat(10) + '</think>',
	])
	assert th_tail_errs.any(it == 'thinking_repetition_loop:repeated_tail')

	// Bounded window and tracked-block cap invariant under large non-repeating stream.
	mut p_bound := StreamParser{}
	for i := 0; i < 400; i++ {
		_ = p_bound.feed('Unique paragraph number ${i} with distinct content bytes here.\n\n')
	}
	_ = p_bound.flush()
	assert p_bound.text_rep.window.len <= rep_window_max_bytes
	assert p_bound.text_rep.block_counts.len <= rep_max_tracked_blocks
	assert !p_bound.text_rep.triggered

	// Markdown dividers and punctuation-only blocks (ASCII + CJK + box-drawing) must never false-positive.
	for div_ch in ['-', '=', ' ', '#', '。', '─', '、', '…'] {
		mut p_div := StreamParser{}
		assert collect_error_codes(mut p_div, [div_ch.repeat(96)]).len == 0
	}
	mut p_cjk_sep := StreamParser{}
	assert collect_error_codes(mut p_cjk_sep, [('。。。。。。。。。。。。\n\n').repeat(5)]).len == 0
	mut p_box_sep := StreamParser{}
	assert collect_error_codes(mut p_box_sep, [('────────────\n\n').repeat(5)]).len == 0
	mut p_sep := StreamParser{}
	assert collect_error_codes(mut p_sep, [('--------------------------------\n\n').repeat(5)]).len == 0

	// H141: non-ASCII CJK and Cyrillic runaway block & tail loops MUST trigger cleanly (incl. split UTF-8 bytes).
	cjk_para := 'これは繰り返しループを検出するためのテスト文章です。\n\n'
	mut p_cjk_blk := StreamParser{}
	assert collect_error_codes(mut p_cjk_blk, [cjk_para.repeat(4)]).any(it == 'content_repetition_loop:repeated_block')
	mut p_cjk_split := StreamParser{}
	cjk_all := cjk_para.repeat(4)
	mut cjk_split_chunks := []string{cap: cjk_all.len}
	for i := 0; i < cjk_all.len; i++ {
		cjk_split_chunks << cjk_all[i..i + 1]
	}
	assert collect_error_codes(mut p_cjk_split, cjk_split_chunks).any(it == 'content_repetition_loop:repeated_block')
	mut p_cjk_tail := StreamParser{}
	cjk_phrase := '日本語の繰り返し出力テストです。'
	assert collect_error_codes(mut p_cjk_tail, [cjk_phrase.repeat(8)]).any(it == 'content_repetition_loop:repeated_tail')

	cyr_para := 'Это повторяющийся тестовый абзац для проверки детектора.\n\n'
	mut p_cyr_blk := StreamParser{}
	assert collect_error_codes(mut p_cyr_blk, [cyr_para.repeat(4)]).any(it == 'content_repetition_loop:repeated_block')
	mut p_cyr_tail := StreamParser{}
	cyr_phrase := 'Повторяющаяся фраза для проверки цикла. '
	assert collect_error_codes(mut p_cyr_tail, [cyr_phrase.repeat(8)]).any(it == 'content_repetition_loop:repeated_tail')
	// Single-repeated non-ASCII word rune must not trigger (matches single ASCII rune policy).
	mut p_cjk_single := StreamParser{}
	assert collect_error_codes(mut p_cjk_single, ['あ'.repeat(48)]).len == 0
	// 2-byte Cyrillic and 4-byte emoji+CJK split UTF-8 byte-by-byte across chunk boundaries.
	cyr_all := cyr_para.repeat(4)
	mut cyr_split := []string{cap: cyr_all.len}
	for i := 0; i < cyr_all.len; i++ {
		cyr_split << cyr_all[i..i + 1]
	}
	mut p_cyr_split := StreamParser{}
	assert collect_error_codes(mut p_cyr_split, cyr_split).any(it == 'content_repetition_loop:repeated_block')
	emoji_para := '😀🚀テスト繰り返しの確認文です。\n\n'
	emoji_all := emoji_para.repeat(4)
	mut emoji_split := []string{cap: emoji_all.len}
	for i := 0; i < emoji_all.len; i++ {
		emoji_split << emoji_all[i..i + 1]
	}
	mut p_emoji_split := StreamParser{}
	assert collect_error_codes(mut p_emoji_split, emoji_split).any(it == 'content_repetition_loop:repeated_block')
	// Distinct CJK/Cyrillic paragraphs (non-repeating) emit zero errors.
	mut p_cjk_ok := StreamParser{}
	assert collect_error_codes(mut p_cjk_ok, [
		'最初の段落ではアーキテクチャとメモリ境界について説明します。\n\n',
		'二番目の段落ではトークナイザキャッシュの動作を確認します。\n\n',
		'三番目の段落では障害分離と再試行制限について述べます。\n\n',
	]).len == 0

	// Code fences and inline backticks are skipped by repetition tracking.
	mut p_code := StreamParser{}
	rep_para := 'This paragraph keeps repeating verbatim over and over again.\n\n'
	assert collect_error_codes(mut p_code, ['```text\n' + rep_para.repeat(5) + '```\n']).len == 0
	mut p_inline := StreamParser{}
	assert collect_error_codes(mut p_inline, [
		'Use `' + loop_phrase.repeat(6) + '` literally.\n',
	]).len == 0

	// Uncommitted 256B-prefix match after 3 identical paragraphs must NOT false-positive mid-stream.
	mut p_pfx := StreamParser{}
	base_para := 'Header segment alpha beta gamma delta epsilon zeta eta theta iota. '.repeat(5)
	assert collect_error_codes(mut p_pfx, [
		base_para + '\n\n',
		base_para + '\n\n',
		base_para + '\n\n',
		base_para[..260],
		' DIVERGENT END.\n\n',
	]).len == 0

	// UTF-8 trim boundary must never start mid-codepoint.
	mut p_utf8 := StreamParser{}
	for i := 0; i < 600; i++ {
		_ = p_utf8.feed('日本語テスト${i}。')
	}
	_ = p_utf8.flush()
	assert p_utf8.text_rep.window.len <= rep_window_max_bytes
	assert p_utf8.text_rep.window.len > 0
	assert (p_utf8.text_rep.window[0] & 0xC0) != 0x80

	// Lone '\r' normalizes as whitespace instead of fusing adjacent words.
	mut r_det := ProseRepetitionDetector{}
	assert r_det.observe('word_one word_two word_three word_four\n\n', false, false) == ''
	assert r_det.observe('word_one\rword_two word_three word_four\n\n', false, false) == ''
	assert r_det.observe('word_one word_two\rword_three word_four\n\n', false, false) == ''
	assert r_det.observe('word_one word_two word_three\rword_four\n\n', false, false) == 'repeated_block'
}

fn test_code_fence_split_close_holdback_and_mistral_ws_only_header() {
	// Closing fence split as '`' + '``' holds back partial backtick and closes cleanly.
	mut p1 := StreamParser{}
	mut out1 := ''
	for d in p1.feed('```xml\ninside\n') {
		out1 += d.content
	}
	assert p1.in_code_fence
	d_hold1 := p1.feed('`')
	assert d_hold1.len == 0
	assert p1.buf == '`'
	assert p1.in_code_fence
	for d in p1.feed('``\n</think>\n') {
		out1 += d.content
	}
	for d in p1.flush() {
		out1 += d.content
	}
	assert !p1.in_code_fence
	assert out1 == '```xml\ninside\n```\n'

	// Closing fence split as '``' + '`' holds back both backticks and closes cleanly.
	mut p2 := StreamParser{}
	mut out2 := ''
	for d in p2.feed('```xml\ninside\n') {
		out2 += d.content
	}
	assert p2.in_code_fence
	d_hold2 := p2.feed('``')
	assert d_hold2.len == 0
	assert p2.buf == '``'
	assert p2.in_code_fence
	for d in p2.feed('`\n</think>\n') {
		out2 += d.content
	}
	for d in p2.flush() {
		out2 += d.content
	}
	assert !p2.in_code_fence
	assert out2 == '```xml\ninside\n```\n'

	// Mistral v15 whitespace-only [TOOL_CALLS] header: bounded mid-stream reset + EOF fail-closed drain.
	mut p_ws_long := StreamParser{
		has_tools: true
	}
	long_deltas := p_ws_long.feed('[TOOL_CALLS]' + ' '.repeat(2100))
	assert long_deltas.len == 0
	assert p_ws_long.buf == ''
	assert p_ws_long.in_tool && p_ws_long.mistral_v15_tool
	flush_long := p_ws_long.flush()
	assert flush_long.len == 0
	assert !p_ws_long.in_tool && !p_ws_long.mistral_v15_tool && p_ws_long.buf == ''

	mut p_ws_eof := StreamParser{
		has_tools: true
	}
	mid_ws := p_ws_eof.feed('[TOOL_CALLS]   ')
	assert mid_ws.len == 0
	end_ws := p_ws_eof.flush()
	assert end_ws.len == 0
	assert !p_ws_eof.in_tool && !p_ws_eof.mistral_v15_tool && p_ws_eof.buf == ''
}
