// Scope: StreamParser handling of stray closing think tags across chunk boundaries and markdown.
// Targets: StreamParser think-tag stripping outside think mode and preservation in fences/backticks.
// Invariants: stray tags stripped mid-stream while code examples and direct tool transitions stay intact.
module cognition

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
