// Scope: Iterative HTML-to-Markdown synthesizer (DOM depth, watermarks, JSON pruning, fences, GFM tables, anchors).
// Targets: html_to_markdown_synth, compute_code_fence, inline_style_display_none, is_nonrendered_serialized_state.
// Invariants: Zero recursion overflow at depth 2000, watermark fallbacks fire only on empty subtrees, hidden JSON pruned.
module web_tools

import strings

fn test_html_to_markdown_deep_dom_iterative_no_stack_overflow() {
	depth := 1800
	open := strings.repeat_string('<div>', depth)
	close := strings.repeat_string('</div>', depth)
	html := '${open}<p>Deep Leaf Content</p>${close}'
	md := html_to_markdown_synth(html)
	assert md == 'Deep Leaf Content'
}

fn test_html_to_markdown_watermark_fallback_aria_title_svg() {
	// Empty button with aria-label -> emits aria-label
	md_empty := html_to_markdown_synth('<button aria-label="Close Dialog"><span>   </span></button>')
	assert md_empty.contains('Close Dialog')

	// Non-empty button with aria-label -> must NOT duplicate aria-label
	md_filled := html_to_markdown_synth('<button aria-label="Close Dialog">Submit</button>')
	assert md_filled.contains('Submit')
	assert !md_filled.contains('Close Dialog')

	// Title fallback on empty widget + SVG <title> fallback without raw SVG path
	md_svg := html_to_markdown_synth('<a title="Home Link" href="https://example.org"></a><svg><title>Revenue Chart</title><path d="M0 0 L10 10"/></svg>')
	assert md_svg.contains('Home Link')
	assert md_svg.contains('Revenue Chart')
	assert !md_svg.contains('M0 0 L10 10')
}

fn test_html_to_markdown_prunes_next_data_and_hidden_json_only() {
	big_json := '{"props":{"pageProps":{"data":"' + strings.repeat(`x`, 600) + '"}}}'
	short_hidden := '{"k":1}'
	html := '<html><body>' + '<script id="__NEXT_DATA__" type="application/json">${big_json}</script>' +
		'<div hidden>${big_json}</div>' +
		'<div style="display: none">${big_json}</div>' +
		'<div style="display: none; display: block !important">${big_json}</div>' +
		'<div hidden>${short_hidden}</div>' +
		'<details><summary>Expand</summary><p>Collapsed Detail Text</p></details>' +
		'<style>.x{color:red}</style><noscript>NoJS</noscript>' +
		'<p>Visible Article</p></body></html>'
	md := html_to_markdown_synth(html)
	assert md.contains('Visible Article')
	assert md.contains('Collapsed Detail Text')
	assert md.contains(short_hidden)
	assert !md.contains('.x{color:red}')
	assert !md.contains('NoJS')
	// The !important display:block override keeps that one visible; the 3 hidden/script copies are pruned.
	assert md.count('pageProps') == 1
}

fn test_html_to_markdown_dynamic_code_fence_and_control_strip() {
	f0, i0 := compute_code_fence('let x = 1;', 'rust')
	assert f0 == '```' && i0 == 'rust'

	f3, _ := compute_code_fence('before\n```\ninner\n```\nafter', 'md')
	assert f3 == '````'

	f_tilde, i_tilde := compute_code_fence('~~~nested~~~', 'lang`weird')
	assert f_tilde == '~~~~' && i_tilde == 'lang`weird'

	// Code controls (<button>Copy</button>) inside <pre> must be stripped
	html := '<pre class="language-v"><button>Copy code</button><code>fn main() {\n\tprintln("```hi```")\n}</code></pre>'
	md := html_to_markdown_synth(html)
	assert md.contains('````v')
	assert md.contains('fn main()')
	assert !md.contains('Copy code')
}

fn test_html_to_markdown_gfm_table_escaping_normalization_and_spans() {
	// Missing <thead> -> empty synthesized header row; pipes escaped; newlines collapsed; ragged rows padded
	html := '<table><tr><td>A|B</td><td>Line1\nLine2</td></tr><tr><td>OnlyOne</td></tr></table>'
	md := html_to_markdown_synth(html)
	lines := md.split('\n')
	assert lines.len == 4
	assert lines[0] == '|  |  |'
	assert lines[1] == '| --- | --- |'
	assert lines[2] == '| A\\|B | Line1 Line2 |'
	assert lines[3] == '| OnlyOne |  |'

	// Huge colspan saturates safely without OOM and falls back cleanly
	span_html := '<table><tr><td colspan="9999999999">Wide Cell</td></tr><tr><td>Left</td><td>Right</td></tr></table>'
	span_md := html_to_markdown_synth(span_html)
	assert span_md.contains('Wide Cell')
	assert span_md.contains('Left | Right')
}

fn test_html_to_markdown_referenced_only_anchors() {
	html := '<nav><a href="#sec-intro">Intro</a></nav>' +
		'<h2 id="sec-intro">Introduction</h2>' +
		'<h2 id="unused-nav-anchor">Unused Section</h2>' +
		'<p id="tbl-col">Col</p><p headers="tbl-col">Cell</p>'
	md := html_to_markdown_synth(html)
	assert md.contains('<span id="sec-intro"></span>')
	assert md.contains('<span id="tbl-col"></span>')
	assert !md.contains('unused-nav-anchor')
}

fn test_html_to_markdown_xss_anchor_id_and_href_filtering() {
	// Finding 1: entity-encoded malicious referenced id containing quotes/angle brackets
	// must NOT emit raw HTML <span id="...">
	enc_xss := 'x&quot;&gt;&lt;script&gt;alert(1)&lt;/script&gt;'
	html_id := '<a href="#${enc_xss}">Jump</a><h2 id="${enc_xss}">Title</h2>'
	md_id := html_to_markdown_synth(html_id)
	assert !md_id.contains('<script>')
	assert !md_id.contains('<span id=')
	assert md_id.contains('Title')

	// Finding 2: obfuscated javascript:/vbscript:/data: hrefs must be stripped; parens/spaces escaped
	html_href := '<a href="java\tscript:alert(1)">Bad1</a> ' +
		'<a href="\x01javascript:alert(2)">Bad2</a> ' +
		'<a href="vbscript:msgbox(1)">Bad3</a> ' +
		'<a href="data:text/html,<script>x</script>">Bad4</a> ' +
		'<a href="https://example.org/a (b)">Good</a>'
	md_href := html_to_markdown_synth(html_href)
	assert !md_href.contains('javascript:')
	assert !md_href.contains('vbscript:')
	assert !md_href.contains('data:text/html')
	assert md_href.contains('[Good](https://example.org/a%20%28b%29)')
}

fn test_w9c2_19_dual_cost_meter_prevents_nested_block_expansion() {
	// Deeply nested blockquote/li/dd tree triggers conversion and output bounds safely without blowup.
	nest_n := 1200
	open := strings.repeat_string('<blockquote><li><dd>', nest_n)
	close := strings.repeat_string('</dd></li></blockquote>', nest_n)
	deep_html := '${open}<p>Leaf</p>${close}'

	// 1. Conversion-op meter trips cleanly when budget is tight.
	mut conv_meter := &MdCostMeter{
		max_conv_ops: 500
	}
	_ = html_to_markdown_synth_with_meter(deep_html, mut conv_meter)
	assert conv_meter.exhausted
	assert conv_meter.conv_ops == 500

	// 2. Text-scan meter trips cleanly on repeated table/pre scans independently of conv_ops.
	tbl_html := '<table>' + strings.repeat_string('<tr><td>cell text payload</td></tr>', 40) +
		'</table>'
	mut scan_meter := &MdCostMeter{
		max_conv_ops: 100_000
		max_scan_ops: 50
	}
	_ = html_to_markdown_synth_with_meter(tbl_html, mut scan_meter)
	assert scan_meter.exhausted
	assert scan_meter.scan_ops == 50

	// 3. Output-byte meter caps emitted Markdown bytes even when conv/scan budgets remain.
	mut out_meter := &MdCostMeter{
		max_out_bytes: 128
	}
	md_out := html_to_markdown_synth_with_meter(deep_html, mut out_meter)
	assert out_meter.exhausted
	assert out_meter.out_bytes <= 128
	assert md_out.len <= 128

	// 4. Default meter completes adversarial nested blockquote/li/dd tree bounded and clean.
	mut def_meter := &MdCostMeter{}
	md_def := html_to_markdown_synth_with_meter(deep_html, mut def_meter)
	assert def_meter.conv_ops <= md_max_conversion_ops
	assert def_meter.scan_ops <= md_max_text_scan_ops
	assert def_meter.out_bytes <= md_max_output_bytes
	assert md_def.len <= md_max_output_bytes

	// 5. Negative charges fail closed immediately.
	mut neg_c := MdCostMeter{}
	assert !neg_c.charge_conv(-1) && neg_c.exhausted
	mut neg_s := MdCostMeter{}
	assert !neg_s.charge_scan(1, -5) && neg_s.exhausted
	mut neg_o := MdCostMeter{}
	assert !neg_o.charge_out(-2) && neg_o.exhausted

	// 6. max_scan_bytes exhaustion stops parsing cleanly.
	mut scan_b := &MdCostMeter{
		max_scan_bytes: 32
	}
	_ = html_to_markdown_synth_with_meter('<p>' + strings.repeat(`A`, 200) + '</p>', mut scan_b)
	assert scan_b.exhausted && scan_b.scan_bytes == 32

	// 7. Truncated HTML, bounded oversized table output, and case-insensitive </SCRIPT> skip.
	md_trunc := html_to_markdown_synth('<div><p>unclosed<SCRIPT>alert(1)</ScRiPt><b>ok</b><table><tr><td>abc')
	assert !md_trunc.contains('alert(1)') && md_trunc.contains('unclosed') && md_trunc.contains('ok')
	mut tbl_out_m := &MdCostMeter{
		max_out_bytes: 40
	}
	md_tbl_cap := html_to_markdown_synth_with_meter(tbl_html, mut tbl_out_m)
	assert tbl_out_m.exhausted && md_tbl_cap.len <= 40
}

fn test_ensure_blank_line_between_blocks_and_budget() {
	assert html_to_markdown_synth('<h1>Title</h1><p>Body</p>') == '# Title\n\nBody'
	assert html_to_markdown_synth('<span>A</span><p>B</p>') == 'A\n\nB'
	mut tight := &MdCostMeter{
		max_out_bytes: 1
	}
	mut w := MdWriter{
		sb:    strings.new_builder(8)
		meter: tight
	}
	w.write_visible('A')
	w.ensure_blank_line()
	assert tight.exhausted && w.sb.str() == 'A'
}
