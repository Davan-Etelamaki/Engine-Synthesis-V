// Scope: Unit and adversarial tests for state-machine multipart Content-Disposition parsing.
// Targets: parse_content_disposition_params, decode_rfc5987_filename, sanitize_multipart_filename, parse_multipart_form.
// Invariants: Quoted semicolons and escaped quotes survive intact, RFC 5987 decodes valid UTF-8,
//             path traversal/control bytes/bad quotes fail closed, and part-count caps hold.
module image_routes

fn test_multipart_state_machine_quoted_semicolons_and_rfc5987() {
	n1, f1 := parse_content_disposition_params('form-data; name="image"; filename="a;b.png"') or {
		panic(err)
	}
	assert n1 == 'image'
	assert f1 == 'a;b.png'

	n2, f2 := parse_content_disposition_params('form-data; name="mask"; filename="say \\"hi\\";x.png"') or {
		panic(err)
	}
	assert n2 == 'mask'
	assert f2 == 'say "hi";x.png'

	// RFC 5987 filename* takes precedence and decodes UTF-8 percent escapes.
	n3, f3 := parse_content_disposition_params("form-data; name=\"file\"; filename=\"fallback.png\"; filename*=UTF-8''my%20file%3B1.png") or {
		panic(err)
	}
	assert n3 == 'file'
	assert f3 == 'my file;1.png'

	// Adversarial rejects: traversal, slash, backslash, control byte, bad quote, bad pct.
	bad_headers := [
		'form-data; name="x"; filename="../escape.png"',
		'form-data; name="x"; filename="a/b.png"',
		'form-data; name="x"; filename="a\\\\b.png"',
		'form-data; name="x"; filename="unterminated.png',
		"form-data; name=\"x\"; filename*=UTF-8''..%2Fetc%2Fpasswd",
		"form-data; name=\"x\"; filename*=UTF-8''bad%ZZ.png",
		"form-data; name=\"x\"; filename*=UTF-8''a%00b.png",
	]
	for hdr in bad_headers {
		if _, _ := parse_content_disposition_params(hdr) {
			assert false, 'malicious/malformed Content-Disposition must be rejected: ${hdr}'
		}
	}

	// End-to-end parse_multipart_form with quoted semicolon filename.
	bnd := '----esvbound123'
	body := '--${bnd}\r\nContent-Disposition: form-data; name="image"; filename="p;q.png"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--${bnd}--\r\n'
	parts := parse_multipart_form(body, 'multipart/form-data; boundary=${bnd}') or { panic(err) }
	assert parts.len == 1
	assert parts[0].name == 'image'
	assert parts[0].filename == 'p;q.png'
	assert parts[0].body.bytestr() == 'PNGDATA'

	// Part-count cap enforcement (> max_multipart_parts rejected).
	mut many := ''
	for i in 0 .. max_multipart_parts + 2 {
		many += '--${bnd}\r\nContent-Disposition: form-data; name="f${i}"\r\n\r\nv\r\n'
	}
	many += '--${bnd}--\r\n'
	if _ := parse_multipart_form(many, 'multipart/form-data; boundary=${bnd}') {
		assert false, 'multipart exceeding max_multipart_parts must be rejected'
	}

	// Quote-aware Content-Type boundary parsing (semicolons inside quotes + unterminated quote).
	b_semi := extract_multipart_boundary('multipart/form-data; note="a;boundary=fake"; boundary="real;b"') or {
		panic(err)
	}
	assert b_semi == 'real;b'
	if _ := extract_multipart_boundary('multipart/form-data; note="unterminated; boundary=abc') {
		assert false, 'unterminated quote in Content-Type must be rejected'
	}
}
