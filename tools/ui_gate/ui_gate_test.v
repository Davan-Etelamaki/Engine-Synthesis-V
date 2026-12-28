// tools/ui_gate/ui_gate_test.v — Unit tests for recursive HTML/SVG DOM parser, SVG security
// inspector (nested attacks, entities, url() allowlist), bidi/zero-width spoof scanner, and
// static WCAG 2.2 checks (positive controls and sabotage negative fixtures).
module main

fn test_dom_parser_nested_entities_methods_and_serializer() {
	html := '<!DOCTYPE html><html lang="en"><head><title>A &amp; B</title></head><body><!--note--><div id="root" class="a b" data-q=unquoted><p>hi &#x21;</p><br><input id="x" type="text"/><script>if (a < b) { console.log("ok"); }</script></div></body></html>'
	doc := parse_html(html)
	assert doc.has_dtd
	root := doc.query_selector('#root') or {
		assert false, 'missing #root'
		return
	}
	assert root.tag_name == 'div'
	assert root.node_name() == 'div'
	assert root.get_attribute('data-q') == 'unquoted'
	assert root.has_attribute('class')
	assert (doc.query_selector('#root p') or { panic('missing #root p') }).text_content() == 'hi !'
	assert (doc.query_selector('script') or { panic('missing script') }).text_content().contains('if (a < b)')
	mut p_node := doc.query_selector('#root p') or { panic('missing #root p') }
	p_node.set_attribute('data-k', 'v"1')
	assert p_node.get_attribute('data-k') == 'v"1'
	assert p_node.outer_html() == '<p data-k="v&quot;1">hi !</p>'
	assert root.inner_html().contains('<br>')
	p_node.remove_attribute('data-k')
	assert !p_node.has_attribute('data-k')
	p_node.remove()
	assert doc.query_selector('#root p') == none
	assert doc.query_selector_all('input').len == 1

	svg := '<svg xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="g"><![CDATA[safe]]></linearGradient></defs><rect fill="url(#g)"/></svg>'
	sdoc := parse_svg(svg)
	assert sdoc.errors.len == 0
	assert sdoc.doc_elem.serialize_xml().contains('<linearGradient id="g"><![CDATA[safe]]></linearGradient>')
	bad_svg := parse_svg('<svg><g></svg>')
	assert bad_svg.errors.len > 0
}

fn test_svg_security_positive_and_negative_fixtures() {
	good := '<svg xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="g"/></defs><rect fill="url(#g)"/></svg>'
	assert audit_svg_security(good).len == 0

	attacks := [
		'<svg xmlns="http://www.w3.org/2000/svg"><g><script>alert(1)</script></g></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><switch><foreignObject><div/></foreignObject></switch></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><defs><animate attributeName="href" to="javascript:alert(1)"/></defs></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><g><animateTransform attributeName="transform" type="rotate"/></g></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><g><set attributeName="href" to="javascript:alert(1)"/></g></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><use href="https://evil.example/x.svg#a"/></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><use xlink:href="https://evil.example/x.svg#a"/></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><a href="&#x6a;avascript:alert(1)"><text>x</text></a></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><rect fill="url(https://evil.example/bg.png)"/></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><rect fill="url(//evil.example/bg.png)"/></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><rect style="background:url(data:image/svg+xml,abc)"/></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"><rect width="1" height="1"/></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><rect fill="\u202eurl(#g)"/></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><text>a\u200bb</text></svg>',
	]
	for a in attacks {
		assert audit_svg_security(a).len > 0, 'expected SVG security rejection for: ${a}'
	}
}

fn test_spoof_unicode_scanner() {
	assert scan_spoof_unicode('clean ASCII text\nline 2', 'ok').len == 0
	bidi := scan_spoof_unicode('abc\u202edef', 'bidi')
	assert bidi.len == 1 && bidi[0].rune == 0x202E && bidi[0].kind == 'bidi_override'
	zw := scan_spoof_unicode('a\u200bb\ufeffc', 'zw')
	assert zw.len == 2
	assert zw[0].rune == 0x200B && zw[0].kind == 'zero_width_invisible'
	assert zw[1].rune == 0xFEFF && zw[1].kind == 'zero_width_invisible'
	iso := scan_spoof_unicode('x\u2066y\u2069z', 'iso')
	assert iso.len == 2 && iso[0].kind == 'bidi_override' && iso[1].kind == 'bidi_override'
}

fn test_wcag_22_positive_and_negative_fixtures() {
	good := '<!DOCTYPE html><html lang="en"><head><meta name="viewport" content="width=device-width, initial-scale=1"><title>Console</title></head><body><nav><button type="button" aria-label="Home Tab">Home</button><button type="button" aria-label="Logs Tab">Logs</button></nav><main><label for="f1">Name</label><input id="f1" type="text" tabindex="0"><label>Wrap <select><option>A</option></select></label><textarea aria-label="Notes" tabindex="-1"></textarea><span id="lbl2">Extra</span><input type="checkbox" aria-labelledby="lbl2"><input type="hidden" value="1"><button type="submit">Go</button><div><button type="button" aria-label="Clear prompt">Clear</button><button type="button" aria-label="Clear history">Clear</button></div></main></body></html>'
	assert audit_wcag_html(good).len == 0

	assert audit_wcag_html('<html><head><title>T</title></head><body><nav></nav><main></main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><title>A</title><title>B</title></head><body><nav></nav><main></main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><title>  </title></head><body><nav></nav><main></main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><meta name="viewport" content="user-scalable=no"><title>T</title></head><body><nav></nav><main></main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><meta name="viewport" content="maximum-scale=1.5"><title>T</title></head><body><nav></nav><main></main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><title>T</title></head><body><nav></nav><main><button tabindex="2">B</button></main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><title>T</title></head><body><nav></nav><main><button tabindex="abc">B</button></main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><title>T</title></head><body><nav></nav><main><div id="d"></div><div id="d"></div></main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><title>T</title></head><body><nav></nav><main><label for="missing">X</label></main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><title>T</title></head><body><nav></nav><main><input id="u" type="text"></main></body></html>').len > 0
	// A2-U1 negative controls: autofocus ban, missing <main>/<nav>, bare/empty button, duplicate sibling button names.
	assert audit_wcag_html('<html lang="en"><head><title>T</title></head><body><nav></nav><main><input id="u" aria-label="U" autofocus></main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><title>T</title></head><body><nav></nav><div>No main</div></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><title>T</title></head><body><main>No nav</main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><title>T</title></head><body><nav></nav><main><button></button></main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><title>T</title></head><body><nav></nav><main><button>+++</button></main></body></html>').len > 0
	assert audit_wcag_html('<html lang="en"><head><title>T</title></head><body><nav></nav><main><button>Run</button><button>Run</button></main></body></html>').len > 0
}
