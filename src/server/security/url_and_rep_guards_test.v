// Scope: White-box unit, negative-control, and stress tests for H529 (O(N) repeated paragraph
//        + 512-char periodic tail DoS detection) and H530 (percent-encoded URL credential scrubbing).
// Targets: detect_repetition_dos_loop, detect_repetition_dos_loop_mode, detect_repeated_paragraph_dos,
//          detect_periodic_tail_dos, percent_decode_bounded, redact_flat_secrets, redact_sensitive_payload.
// Invariants: text vs thinking calibration preserves prose, >= 24-char paragraphs & period=180..512 tails
//             trip in O(N) time, malformed %XX never panics, literal '&' and clean URLs stay intact.
module security

import strings
import time
import x.json2

fn test_h529_repeated_paragraphs_and_thinking_calibration() {
	// Short repeated phrases (< 24 normalized chars) interleaved with distinct prose pass.
	short_ok := 'Short note here.\n\nAlpha detail one two three.\n\nShort note here.\n\nBeta detail four five six.\n\nShort note here.\n\nGamma detail seven eight nine.\n\nShort note here.\n\n'
	assert !detect_repetition_dos_loop(short_ok).detected

	// 3x repeated >= 24-char interleaved paragraph passes in text mode (< 4 threshold).
	para := 'This paragraph explains boundary invariants clearly and cleanly.'
	para_3 := '${para}\n\nFirst unique bridge text.\n\n${para}\n\nSecond unique bridge text.\n\n${para}\n\n'
	assert !detect_repetition_dos_loop(para_3).detected

	// 4x repeated >= 24-char paragraph with whitespace, CRLF, blank-line spaces, and case drift trips.
	para_4_drift := '${para}\r\n \t\r\n${para.to_lower().replace(' ', '  ')}\n\n${para.to_upper()}\n   \n${para}'
	r_p4 := detect_repetition_dos_loop(para_4_drift)
	assert r_p4.detected && r_p4.reason == 'repeated_paragraph_loop'
	assert r_p4.chunk_len == para.len && r_p4.repeat_count == 4

	// Non-consecutive 4x repeated paragraph trips in text mode even with unique separators.
	para_inter := '${para}\n\nUnique A.\n\n${para}\n\nUnique B.\n\n${para}\n\nUnique C.\n\n${para}\n\n'
	r_inter := detect_repetition_dos_loop(para_inter)
	assert r_inter.detected && r_inter.reason == 'repeated_paragraph_loop'

	// Thinking mode allows up to 7 repeats (both consecutive and interleaved), trips on 8th.
	assert !detect_repetition_dos_loop_mode('${para}\n\n'.repeat(7), true).detected
	r_th8 := detect_repetition_dos_loop_mode('${para}\n\n'.repeat(8), true)
	assert r_th8.detected && r_th8.reason == 'repeated_paragraph_loop' && r_th8.repeat_count == 8

	// Non-ASCII CJK and Cyrillic repeated paragraphs trip; punctuation-only dividers never false-positive.
	cjk_para := 'これは繰り返し段落検出のための日本語テスト文章です。'
	r_cjk := detect_repetition_dos_loop('${cjk_para}\n\n'.repeat(4))
	assert r_cjk.detected && r_cjk.reason == 'repeated_paragraph_loop'
	cyr_para := 'Это повторяющийся тестовый абзац для проверки детектора.'
	r_cyr := detect_repetition_dos_loop('${cyr_para}\n\n'.repeat(4))
	assert r_cyr.detected && r_cyr.reason == 'repeated_paragraph_loop'
	for div in ['--------------------------------\n\n', '================================\n\n',
		'。。。。。。。。。。。。。。。。\n\n'] {
		assert !detect_repeated_paragraph_dos(div.repeat(8), 4).detected
	}
	assert !detect_periodic_tail_dos('─'.repeat(180).repeat(4), 101, 512, 3).detected

	// Ring eviction stays strictly bounded under > rep_dos_max_tracked_paras unique paragraphs.
	mut uniq_sb := strings.new_builder(24_000)
	for i in 0 .. rep_dos_max_tracked_paras + 100 {
		uniq_sb.write_string('Distinct paragraph index ${i} with unique marker payload.\n\n')
	}
	assert !detect_repetition_dos_loop(uniq_sb.str()).detected
}

fn test_h529_extended_periodic_tail_and_linear_stress() {
	// Period = 180 chars repeated 3x trips; 2x passes; trailing whitespace still caught.
	mut u180_sb := strings.new_builder(180)
	for i in 0 .. 18 {
		u180_sb.write_string('seg${i:02d}_abx_')
	}
	u180 := u180_sb.str()
	assert u180.len == 180
	assert !detect_repetition_dos_loop(u180.repeat(2)).detected
	r180 := detect_repetition_dos_loop('header text. ' + u180.repeat(3) + '\n  \n')
	assert r180.detected && r180.reason == 'repeated_chunk_loop'
	assert r180.chunk_len == 180 && r180.repeat_count >= 3

	// Thinking mode allows 7x of period=180, trips on 8x.
	assert !detect_repetition_dos_loop_mode(u180.repeat(7), true).detected
	r180_th := detect_repetition_dos_loop_mode(u180.repeat(8), true)
	assert r180_th.detected && r180_th.reason == 'repeated_chunk_loop' && r180_th.chunk_len == 180

	// Period = 512 chars (exact upper cap) trips at 3x; 513 chars does not trip tail check.
	mut u512_sb := strings.new_builder(512)
	for i in 0 .. 64 {
		u512_sb.write_string('b${i:02d}_${(i * 37) % 97:02d}x_')
	}
	u512 := u512_sb.str()
	assert u512.len == 512
	r512 := detect_repetition_dos_loop(u512.repeat(3))
	assert r512.detected && r512.reason == 'repeated_chunk_loop' && r512.chunk_len == 512
	u513 := u512 + 'Z'
	assert !detect_periodic_tail_dos(u513.repeat(3), 101, rep_dos_tail_max_period, 3).detected

	// Multi-byte UTF-8 periodic tails (3-byte CJK, 2-byte Cyrillic, 4-byte emoji+CJK) trip cleanly.
	cjk_tail := 'あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらり'
	assert cjk_tail.len == 120
	r_cjk_t := detect_repetition_dos_loop(cjk_tail.repeat(3))
	assert r_cjk_t.detected && r_cjk_t.reason == 'repeated_chunk_loop' && r_cjk_t.chunk_len == 120

	cyr_tail := 'абвгдежзийклмнопрстуфхцчшщъыьэюяАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ'
	assert cyr_tail.len == 128
	r_cyr_t := detect_repetition_dos_loop(cyr_tail.repeat(3))
	assert r_cyr_t.detected && r_cyr_t.reason == 'repeated_chunk_loop' && r_cyr_t.chunk_len == 128

	emoji_tail := '😀🚀🎉🔥✨🎯💡🧪🔒🛡️' + cjk_tail
	r_em_t := detect_repetition_dos_loop(emoji_tail.repeat(3))
	assert r_em_t.detected && r_em_t.reason == 'repeated_chunk_loop'
		&& r_em_t.chunk_len == emoji_tail.len

	// Linear-time stress check on ~250 KB non-repeating multi-paragraph document.
	mut big := strings.new_builder(260_000)
	for i in 0 .. 2500 {
		big.write_string('Paragraph ${i:05d} documents deterministic cache key validation step ${i * 7}.\n\n')
	}
	big_text := big.str()
	t0 := time.now()
	res_big := detect_repetition_dos_loop(big_text)
	elapsed_ms := time.since(t0).milliseconds()
	assert !res_big.detected
	assert elapsed_ms < 2000, 'O(N) repetition scan took ${elapsed_ms}ms on ${big_text.len} bytes'
}

fn test_h530_percent_encoded_url_and_query_secret_scrubbing() {
	mut sc := new_secret_scrubber(8, 6)
	sc.remember_secret('s@cr:t!9')

	// Safe bounded percent-decode never panics on malformed %zz, truncated %, or %2.
	assert percent_decode_bounded('a%3Ab%253Ac%zz%2%', 2, 128) == 'a:b:c%zz%2%'
	assert percent_decode_bounded('%40%26%2540', 2, 128) == '@&@'

	// Authority credentials: plain, literal '&', encoded %3A/%40, double-encoded %253A/%2540, malformed %zz.
	auth_cases := [
		'https://alice:hunter2@api.example.com/v1',
		'https://alice:p&w@api.example.com/v1',
		'https://alice%3Ahunter2@api.example.com/v1',
		'https://alice:p%40ss%3A123@api.example.com/v1',
		'https://alice%253Ahunter2@api.example.com/v1',
		'https://alice:bad%zz%3Apass@api.example.com/v1',
		'https://alice%3Ahunter2%40api.example.com/v1',
		'https://alice%253Ahunter2%2540api.example.com/v1',
	]
	for u in auth_cases {
		red := redact_flat_secrets(u, &sc)
		assert !red.contains('hunter2'), 'leaked password in ${u} -> ${red}'
		assert !red.contains('p&w'), 'leaked literal-& password in ${u} -> ${red}'
		assert !red.contains('p%40ss'), 'leaked encoded password in ${u} -> ${red}'
		assert !red.contains('bad%zz%3Apass'), 'leaked malformed-%zz password in ${u} -> ${red}'
		assert red.contains('[REDACTED_SECRET]'), 'missing redaction marker for ${u} -> ${red}'
		assert red.contains('api.example.com/v1'), 'host/path mangled for ${u} -> ${red}'
	}

	// Query params: literal '&' separator, encoded %26 inside value, encoded key name, short password,
	// non-sensitive param carrying encoded Bearer/remembered secret/nested URL, and fragment token.
	q1 := 'https://api.example.com/data?a=1&password=p%26w%40d&%61%70%69%5f%6b%65%79=k123&safe=ok'
	r_q1 := redact_flat_secrets(q1, &sc)
	assert !r_q1.contains('p%26w%40d') && !r_q1.contains('k123')
	assert r_q1 == 'https://api.example.com/data?a=1&password=[REDACTED_SECRET]&%61%70%69%5f%6b%65%79=[REDACTED_SECRET]&safe=ok'

	q2 := 'https://api.example.com/cb?note=s%40cr%3At%219&q=Bearer%20tok_value_999&bad=%zz%2&ok=1'
	r_q2 := redact_flat_secrets(q2, &sc)
	assert !r_q2.contains('s%40cr%3At%219') && !r_q2.contains('tok_value_999')
	assert r_q2.contains('note=[REDACTED_SECRET]') && r_q2.contains('q=Bearer [REDACTED_TOKEN]')
	assert r_q2.contains('&bad=%zz%2&ok=1')

	q_short := 'https://api.example.com/login?pwd=a%3Ab&ok=1'
	assert redact_flat_secrets(q_short, &sc) == 'https://api.example.com/login?pwd=[REDACTED_SECRET]&ok=1'

	q_nested := 'https://api.example.com/go?next=https%3A%2F%2Fbob%3Asec%26ret%40evil.com%2Fp&ok=1'
	r_qn := redact_flat_secrets(q_nested, &sc)
	assert !r_qn.contains('sec%26ret') && !r_qn.contains('sec&ret')
	assert r_qn.contains('[REDACTED_SECRET]') && r_qn.ends_with('&ok=1')

	q_frag := 'https://app.example.com/done#access_token=frag_tok_1234&tab=home'
	r_qf := redact_flat_secrets(q_frag, &sc)
	assert !r_qf.contains('frag_tok_1234') && r_qf == 'https://app.example.com/done#access_token=[REDACTED_SECRET]&tab=home'

	// Standalone percent-encoded URL in flat text and inside JSON via redact_json_any/redact_sensitive_payload.
	enc_standalone := 'redirect=https%3A%2F%2Fbob%3Apass99%40evil.example%2Fx&ok=1'
	r_es := redact_flat_secrets(enc_standalone, &sc)
	assert !r_es.contains('pass99') && r_es.contains('[REDACTED_SECRET]') && r_es.ends_with('&ok=1')

	json_url := '{"url":"https://alice:p%253Ass%40api.example.com/v2?token=tok%253Aabc123&mode=fast","%70assword":"enc_key_pw"}'
	r_ju := redact_sensitive_payload(json_url, &sc)
	assert !r_ju.contains('p%253Ass') && !r_ju.contains('tok%253Aabc123')
		&& !r_ju.contains('enc_key_pw')
	dec_ju := json2.decode[json2.Any](r_ju) or { panic('redacted JSON invalid: ${r_ju}') }
	m_ju := dec_ju.as_map()
	assert (m_ju['url'] or { json2.Any('') }).str().contains('mode=fast')
	assert (m_ju['%70assword'] or { json2.Any('') }).str() == '[REDACTED_SECRET]'

	// Negative controls: clean non-secret URLs, port numbers, @ in path, malformed %zz, C/JS comments, and clean encoded redirect stay exact.
	clean_urls := [
		'https://example.com:8443/api/v1?q=hello%20world&page=2',
		'https://example.com/@alice/posts?filter=a%253Ab&tag=100%zz%2',
		'https://example.com/go?next=https%3A%2F%2Fexample.com%2Fdocs&ok=1',
		'https://example.com/page#section-2',
		'redirect=https%3A%2F%2Fexample.com%2Fclean%20page&ok=1',
		'https://[::1]:8080/health?ok=1',
		'// comment line with foo=bar and //todo/fix?x=1',
	]
	for cu in clean_urls {
		assert redact_flat_secrets(cu, &sc) == cu, 'clean URL mutated: ${cu}'
	}

	// RFC 3986 IPv6 brackets, ';'/','/'\' inside userinfo/query, trailing prose ','/';' preserved.
	ipv6_url := 'https://[::1]:8080/path?api_key=ipv6_secret#access_token=frag_ipv6'
	r_ipv6 := redact_flat_secrets(ipv6_url, &sc)
	assert r_ipv6 == 'https://[::1]:8080/path?api_key=[REDACTED_SECRET]#access_token=[REDACTED_SECRET]'
	assert redact_flat_secrets(r_ipv6, &sc) == r_ipv6

	delim_url := 'See https://DOM\\alice:p,w;x@api.example.com/a;api_key=mat_sec?k=1,2;password=p;w&ok=1, then stop;'
	r_delim := redact_flat_secrets(delim_url, &sc)
	assert !r_delim.contains('p,w;x') && !r_delim.contains('mat_sec') && !r_delim.contains('p;w')
	assert r_delim.contains('k=1,2') && r_delim.ends_with('&ok=1, then stop;')
	assert redact_flat_secrets(r_delim, &sc) == r_delim

	// Double-encoded nested URLs (incl. inside outer query param) scrub cleanly and are strictly idempotent.
	dbl_nest := 'https://a.example/?outer=https%3A%2F%2Fb.example%2F%3Finner%3Dhttps%253A%252F%252Fbob%253Apw99%2540evil.com&ok=1'
	r_dn := redact_flat_secrets(dbl_nest, &sc)
	assert !r_dn.contains('pw99') && r_dn.contains('[REDACTED_SECRET]') && r_dn.ends_with('&ok=1')
	assert redact_flat_secrets(r_dn, &sc) == r_dn

	// Percent-encoded '?', '&', '=' in paths, keyless query segments, and relative '/...?key=val'.
	enc_q_path := 'https://api.example.com/cb%3Fpassword%3Dpath_secret123'
	r_eqp := redact_flat_secrets(enc_q_path, &sc)
	assert !r_eqp.contains('path_secret123') && r_eqp.contains('[REDACTED_SECRET]')
	assert redact_flat_secrets(r_eqp, &sc) == r_eqp

	keyless_q := 'https://api.example.com/cb?password%3Dkl_secret&ok=1'
	r_kl := redact_flat_secrets(keyless_q, &sc)
	assert !r_kl.contains('kl_secret') && r_kl.contains('[REDACTED_SECRET]') && r_kl.ends_with('&ok=1')
	assert redact_flat_secrets(r_kl, &sc) == r_kl

	keyless_url_q := 'https://api.example.com/cb?https%3A%2F%2Fbob%3Apass_kl%40evil.com&ok=1'
	r_klu := redact_flat_secrets(keyless_url_q, &sc)
	assert !r_klu.contains('pass_kl') && r_klu.contains('[REDACTED_SECRET]') && r_klu.ends_with('&ok=1')
	assert redact_flat_secrets(r_klu, &sc) == r_klu

	rel_q := 'https://api.example.com/go?next=%2Flogin%3Fpassword%3Drel_secret%26mode%3Dfast&ok=1'
	r_rel := redact_flat_secrets(rel_q, &sc)
	assert !r_rel.contains('rel_secret') && r_rel.contains('[REDACTED_SECRET]') && r_rel.ends_with('&ok=1')
	assert redact_flat_secrets(r_rel, &sc) == r_rel

	// Scheme-relative URLs (with userinfo and query secret).
	sr1 := 'src="//user:sr_pass@api.example.com/x?api_key=sr_key&ok=1"'
	r_sr1 := redact_flat_secrets(sr1, &sc)
	assert r_sr1 == 'src="//[REDACTED_SECRET]@api.example.com/x?api_key=[REDACTED_SECRET]&ok=1"'
	assert redact_flat_secrets(r_sr1, &sc) == r_sr1

	// >4096-byte padded segments: catch secrets past byte 4096 without truncating trailing bytes.
	pad := 'a'.repeat(4096)
	pad_bearer := 'https://api.example.com/p?d=${pad}%20Bearer%20secret_token_999&tail=keep_me'
	r_pb := redact_flat_secrets(pad_bearer, &sc)
	assert !r_pb.contains('secret_token_999') && r_pb.contains('[REDACTED_TOKEN]')
	assert r_pb.ends_with('&tail=keep_me') && r_pb.len > 4096
	assert redact_flat_secrets(r_pb, &sc) == r_pb

	pad_url := 'https://api.example.com/p?d=${pad}https%3A%2F%2Fbob%3Apad_sec%40evil.com&tail=keep_me'
	r_pu := redact_flat_secrets(pad_url, &sc)
	assert !r_pu.contains('pad_sec') && r_pu.contains('[REDACTED_SECRET]')
	assert r_pu.ends_with('&tail=keep_me') && r_pu.len > 4096
	assert redact_flat_secrets(r_pu, &sc) == r_pu

	// R2-1: Triple-encoded authority, scheme, path query, and param key.
	tri_cases := [
		'https://alice%25253Ahunter2%252540api.example.com/v1',
		'https%25253A%25252F%25252Fbob%25253Ahunter2%252540evil.com%25252Fp',
		'https://api.example.com/cb%25253Fpassword%25253Dhunter2',
		'https://api.example.com/cb?%252570assword=hunter2&ok=1',
	]
	for tu in tri_cases {
		r_tu := redact_flat_secrets(tu, &sc)
		assert !r_tu.contains('hunter2'), 'triple-encoded secret leaked for ${tu} -> ${r_tu}'
		assert r_tu.contains('[REDACTED_SECRET]'), 'missing redaction for ${tu} -> ${r_tu}'
		assert redact_flat_secrets(r_tu, &sc) == r_tu, 'not idempotent for ${tu}'
	}

	// R2-2: Earlier hit (c_ch==true) + trailing URL straddling 4096B boundary (+ triple-encoded boundary).
	b_pad := 'b'.repeat(4052)
	straddle := 'https://api.example.com/p?d=Bearer%20tok_secret_1%20${b_pad}https%3A%2F%2Fbob%3Apass_at_boundary%40evil.com&tail=end'
	r_str := redact_flat_secrets(straddle, &sc)
	assert !r_str.contains('pass_at_boundary') && !r_str.contains('tok_secret_1')
	assert r_str.contains('[REDACTED_TOKEN]') && r_str.contains('[REDACTED_SECRET]')
		&& r_str.ends_with('&tail=end')
	assert redact_flat_secrets(r_str, &sc) == r_str

	tri_straddle := 'https://api.example.com/p?d=Bearer%20tok_secret_2%20${b_pad}https%25253A%25252F%25252Fbob%25253Atri_bnd%252540evil.com&tail=end'
	r_tstr := redact_flat_secrets(tri_straddle, &sc)
	assert !r_tstr.contains('tri_bnd') && !r_tstr.contains('tok_secret_2')
	assert r_tstr.contains('[REDACTED_TOKEN]') && r_tstr.contains('[REDACTED_SECRET]')
		&& r_tstr.ends_with('&tail=end')
	assert redact_flat_secrets(r_tstr, &sc) == r_tstr

	// R2-3: Sibling password= alongside nested URL inside encoded param value (no short-circuit).
	sib_nest := 'https://a.example/?extra=https%3A%2F%2Fbob%3Apw1%40evil.com%26password%3Dtop_secret&ok=1'
	r_sn := redact_flat_secrets(sib_nest, &sc)
	assert !r_sn.contains('pw1') && !r_sn.contains('top_secret')
	assert r_sn.count('[REDACTED_SECRET]') == 2 && r_sn.ends_with('&ok=1')
	assert redact_flat_secrets(r_sn, &sc) == r_sn

	// R2-5: Encoded ';' matrix param and '%23' fragment token inside query value.
	enc_semi := 'https://api.example.com/a%3Bapi_key%3Dmat_sec'
	r_esemi := redact_flat_secrets(enc_semi, &sc)
	assert !r_esemi.contains('mat_sec') && r_esemi.contains('[REDACTED_SECRET]')
	assert redact_flat_secrets(r_esemi, &sc) == r_esemi

	enc_frag := 'https://api.example.com/go?next=%2Fpage%23access_token%3Dtok1234&ok=1'
	r_efrag := redact_flat_secrets(enc_frag, &sc)
	assert !r_efrag.contains('tok1234') && r_efrag.contains('[REDACTED_SECRET]')
		&& r_efrag.ends_with('&ok=1')
	assert redact_flat_secrets(r_efrag, &sc) == r_efrag

	// Fast-path maybe_redact_core_secrets skips cloning when no secret or pattern matches.
	assert maybe_redact_core_secrets('plain_clean_value', &sc) == 'plain_clean_value'
	assert maybe_redact_core_secrets('s@cr:t!9', &sc) == '[REDACTED_SECRET]'
	assert maybe_redact_core_secrets('Bearer secret_tok_999', &sc) == 'Bearer [REDACTED_TOKEN]'

	// Idempotence: second pass equals first pass.
	once := redact_flat_secrets(q1, &sc)
	assert redact_flat_secrets(once, &sc) == once
}
