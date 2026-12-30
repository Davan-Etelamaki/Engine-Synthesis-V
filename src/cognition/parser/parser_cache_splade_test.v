// Scope: Differential oracle, node-cap, H228 DoS regression, array guard, and template tests for parser_cache_splade.v.
// Targets: new_aho_corasick_matcher, find_all_leftmost_longest, aho_corasick_max_nodes, JsonDegenerationGuard, format_text_prep_template.
// Invariants: exact leftmost-longest parity vs naive oracle, duplicate first-index tie-break, UTF-8 byte safety,
//   fail-closed node/array-frame errors, exact template cursor advance, and O(N) runtime invariant under varying L_max.
module parser

import time

// Independent naive leftmost-longest reference oracle: scans from pos for the
// earliest matching start offset and picks the longest matching pattern (first
// index on duplicate texts), returning (matches, bytes_compared).
fn naive_leftmost_longest_oracle(patterns []AddedTokenPattern, text string) ([]AddedTokenMatch, u64) {
	mut out := []AddedTokenMatch{}
	mut work := u64(0)
	mut pos := 0
	for pos < text.len {
		mut best_pat := -1
		mut best_len := 0
		for idx, pat in patterns {
			if pat.text.len == 0 || pat.text.len > text.len - pos {
				continue
			}
			if pat.text.len <= best_len {
				continue
			}
			mut ok := true
			for k := 0; k < pat.text.len; k++ {
				work++
				if text[pos + k] != pat.text[k] {
					ok = false
					break
				}
			}
			if ok {
				best_pat = idx
				best_len = pat.text.len
			}
		}
		if best_pat >= 0 {
			out << AddedTokenMatch{
				start:      pos
				end:        pos + best_len
				pattern_id: best_pat
				token_id:   patterns[best_pat].token_id
			}
			pos += best_len
		} else {
			pos++
		}
	}
	return out, work
}

fn test_aho_corasick_leftmost_longest_differential_oracle() {
	// Input validation.
	if _ := new_aho_corasick_matcher([]AddedTokenPattern{}) {
		assert false, 'empty pattern list must fail'
	}
	if _ := new_aho_corasick_matcher([AddedTokenPattern{
		text:     ''
		token_id: 1
	}]) {
		assert false, 'empty pattern text must fail'
	}

	// Node-cap fail-closed check: single pattern of length aho_corasick_max_nodes
	// requires root + aho_corasick_max_nodes nodes and must return an error.
	mut cap_err := ''
	if _ := new_aho_corasick_matcher([
		AddedTokenPattern{
			text:     'a'.repeat(aho_corasick_max_nodes)
			token_id: 1
		},
	]) {
		assert false, 'oversized pattern dictionary must fail node cap'
	} else {
		cap_err = err.msg()
	}
	assert cap_err.contains('node cap reached'), 'unexpected cap error: ${cap_err}'

	// Zero-value matcher safety.
	empty_m := AhoCorasickMatcher{}
	assert empty_m.find_all_leftmost_longest('abc').len == 0

	pattern_sets := [
		[
			AddedTokenPattern{
				text:     'a'
				token_id: 1
			},
			AddedTokenPattern{
				text:     'aa'
				token_id: 2
			},
			AddedTokenPattern{
				text:     'aaa'
				token_id: 3
			},
			AddedTokenPattern{
				text:     'aab'
				token_id: 4
			},
		],
		[
			AddedTokenPattern{
				text:     'ab'
				token_id: 10
			},
			AddedTokenPattern{
				text:     'bcd'
				token_id: 11
			},
			AddedTokenPattern{
				text:     'b'
				token_id: 12
			},
			AddedTokenPattern{
				text:     'abc'
				token_id: 13
			},
			AddedTokenPattern{
				text:     'bc'
				token_id: 14
			},
			AddedTokenPattern{
				text:     'ab'
				token_id: 99
			}, // duplicate must keep first index (token_id 10)
		],
		[
			AddedTokenPattern{
				text:     'x'
				token_id: 20
			},
			AddedTokenPattern{
				text:     'é'
				token_id: 21
			},
			AddedTokenPattern{
				text:     'é€'
				token_id: 22
			},
			AddedTokenPattern{
				text:     '😀'
				token_id: 23
			},
			AddedTokenPattern{
				text:     '\x80\xff'
				token_id: 24
			},
		],
		[
			AddedTokenPattern{
				text:     'abc'
				token_id: 30
			},
			AddedTokenPattern{
				text:     'b'
				token_id: 31
			},
			AddedTokenPattern{
				text:     'bc'
				token_id: 32
			},
			AddedTokenPattern{
				text:     'a' + 'bc'.repeat(16) + 'z'
				token_id: 33
			},
		],
		// (a) Single-byte-only pattern set.
		[
			AddedTokenPattern{
				text:     'a'
				token_id: 40
			},
			AddedTokenPattern{
				text:     'b'
				token_id: 41
			},
			AddedTokenPattern{
				text:     'z'
				token_id: 42
			},
		],
		// (b) Pattern strictly longer than short edge texts.
		[
			AddedTokenPattern{
				text:     'abcdefghij'
				token_id: 50
			},
		],
		// (d) Duplicate 'abc' alongside shorter 'ab' (first 'abc' token_id 61 wins).
		[
			AddedTokenPattern{
				text:     'ab'
				token_id: 60
			},
			AddedTokenPattern{
				text:     'abc'
				token_id: 61
			},
			AddedTokenPattern{
				text:     'abc'
				token_id: 99
			},
		],
	]

	edge_texts := [
		'',
		'a',
		'b',
		'aa',
		'aaa',
		'aaaa',
		'aab',
		'ab',
		'abc',
		'abcd',
		'abcdefghi',
		'abcdefghij',
		'zzno_matchzz',
		'z_____', // (c) single match at index 0 only
		'_____z', // (c) single match at text.len - 1 only
		'é',
		'é€',
		'é€😀x\x80\xffé',
		'a' + 'bc'.repeat(16) + 'y',
		'a' + 'bc'.repeat(16) + 'z',
	]
	for pset in pattern_sets {
		ac := new_aho_corasick_matcher(pset) or { panic(err) }
		for txt in edge_texts {
			got := ac.find_all_leftmost_longest(txt)
			want, _ := naive_leftmost_longest_oracle(pset, txt)
			assert got == want, 'oracle mismatch for text=${txt.bytes()}: got=${got} want=${want}'
		}
	}

	// Deterministic pseudo-random overlapping corpus over alphabet {a, b, c}.
	rng_pats := [
		AddedTokenPattern{
			text:     'a'
			token_id: 1
		},
		AddedTokenPattern{
			text:     'ab'
			token_id: 2
		},
		AddedTokenPattern{
			text:     'abc'
			token_id: 3
		},
		AddedTokenPattern{
			text:     'bc'
			token_id: 4
		},
		AddedTokenPattern{
			text:     'b'
			token_id: 5
		},
		AddedTokenPattern{
			text:     'cab'
			token_id: 6
		},
		AddedTokenPattern{
			text:     'aba'
			token_id: 7
		},
		AddedTokenPattern{
			text:     'aa'
			token_id: 8
		},
		AddedTokenPattern{
			text:     'abab'
			token_id: 9
		},
	]
	ac_rng := new_aho_corasick_matcher(rng_pats) or { panic(err) }
	mut state := u64(0x2545f4914f6cdd1d)
	for trial := 0; trial < 200; trial++ {
		n := trial % 97
		mut buf := []u8{len: n}
		for i := 0; i < n; i++ {
			state = state * 6364136223846793005 + 1442695040888963407
			buf[i] = u8(`a` + int((state >> 56) % 3))
		}
		txt := buf.bytestr()
		got := ac_rng.find_all_leftmost_longest(txt)
		want, _ := naive_leftmost_longest_oracle(rng_pats, txt)
		assert got == want, 'fuzz mismatch at trial=${trial}: got=${got} want=${want}'
	}
}

fn test_aho_corasick_h228_dos_linear_time_regression() {
	dos_pats_32 := [
		AddedTokenPattern{
			text:     'a'
			token_id: 1
		},
		AddedTokenPattern{
			text:     'a'.repeat(32) + 'b'
			token_id: 2
		},
	]
	dos_pats_512 := [
		AddedTokenPattern{
			text:     'a'
			token_id: 1
		},
		AddedTokenPattern{
			text:     'a'.repeat(512) + 'b'
			token_id: 2
		},
	]
	benign_pats := [
		AddedTokenPattern{
			text:     'a'
			token_id: 1
		},
	]
	dos_ac_32 := new_aho_corasick_matcher(dos_pats_32) or { panic(err) }
	dos_ac_512 := new_aho_corasick_matcher(dos_pats_512) or { panic(err) }
	benign_ac := new_aho_corasick_matcher(benign_pats) or { panic(err) }

	n := 65536
	text := 'a'.repeat(n)
	text_quarter := 'a'.repeat(n / 4)

	// Correctness check: every single 'a' matches token_id 1 with zero overlaps.
	res_32 := dos_ac_32.find_all_leftmost_longest(text)
	res_512 := dos_ac_512.find_all_leftmost_longest(text)
	assert res_32.len == n && res_512.len == n
	assert res_512[0] == AddedTokenMatch{
		start:      0
		end:        1
		pattern_id: 0
		token_id:   1
	}
	assert res_512[n - 1] == AddedTokenMatch{
		start:      n - 1
		end:        n
		pattern_id: 0
		token_id:   1
	}

	// Sparse-hit check: single trailing match at text.len - 1 emits exactly 1 match.
	trail_res := benign_ac.find_all_leftmost_longest('x'.repeat(n - 1) + 'a')
	assert trail_res.len == 1
	assert trail_res[0] == AddedTokenMatch{
		start:      n - 1
		end:        n
		pattern_id: 0
		token_id:   1
	}

	// Warmup all matchers, then take min of 5 runs to avoid scheduler jitter.
	// Varying L_max by 16x (32 vs 512) at fixed N=65536 directly distinguishes
	// O(N) reversed AC (~1x) from O(N * L_max) rewind scanning (~16x).
	_ = benign_ac.find_all_leftmost_longest(text)
	_ = dos_ac_32.find_all_leftmost_longest(text)
	_ = dos_ac_512.find_all_leftmost_longest(text)
	mut benign_min := i64(1) << 60
	mut dos_32_min := i64(1) << 60
	mut dos_512_min := i64(1) << 60
	mut quarter_min := i64(1) << 60
	for _ in 0 .. 5 {
		t0 := time.sys_mono_now()
		rb := benign_ac.find_all_leftmost_longest(text)
		dt_b := time.sys_mono_now() - t0
		assert rb.len == n
		if dt_b < benign_min {
			benign_min = dt_b
		}

		t1 := time.sys_mono_now()
		r32 := dos_ac_32.find_all_leftmost_longest(text)
		dt_32 := time.sys_mono_now() - t1
		assert r32.len == n
		if dt_32 < dos_32_min {
			dos_32_min = dt_32
		}

		t2 := time.sys_mono_now()
		r512 := dos_ac_512.find_all_leftmost_longest(text)
		dt_512 := time.sys_mono_now() - t2
		assert r512.len == n
		if dt_512 < dos_512_min {
			dos_512_min = dt_512
		}

		t3 := time.sys_mono_now()
		rq := dos_ac_512.find_all_leftmost_longest(text_quarter)
		dt_q := time.sys_mono_now() - t3
		assert rq.len == n / 4
		if dt_q < quarter_min {
			quarter_min = dt_q
		}
	}
	ratio_lmax := f64(dos_512_min) / f64(if dos_32_min > 0 { dos_32_min } else { 1 })
	ratio_vs_benign := f64(dos_512_min) / f64(if benign_min > 0 { benign_min } else { 1 })
	scale_ratio := f64(dos_512_min) / f64(if quarter_min > 0 { quarter_min } else { 1 })
	assert dos_512_min < 250_000_000, 'DoS scan exceeded 250ms budget: ${dos_512_min}ns'
	assert ratio_lmax <= 3.0, 'DoS matcher depends on L_max (32 vs 512): ratio=${ratio_lmax:.2f}x (l512=${dos_512_min}ns l32=${dos_32_min}ns)'
	assert ratio_vs_benign <= 3.0, 'DoS matcher exceeded 3x benign baseline: ratio=${ratio_vs_benign:.2f}x (l512=${dos_512_min}ns benign=${benign_min}ns)'
	assert scale_ratio <= 8.0, 'DoS matcher scaling superlinear: 4x input ratio=${scale_ratio:.2f}x'
}

fn test_json_degeneration_guard_array_errors_and_text_prep_template() {
	// Kills parser_cache_splade.v:114 [silent_err_flip] return error -> return.
	mut guard := new_json_degeneration_guard(JsonDegenerationGuardConfig{
		max_consecutive_whitespaces: 4
		max_json_array_length:       2
	})
	mut no_frame_err := ''
	guard.record_array_item() or { no_frame_err = err.msg() }
	assert no_frame_err == 'no active JSON array frame'

	mut exit_empty_err := ''
	guard.exit_array() or { exit_empty_err = err.msg() }
	assert exit_empty_err == 'no active JSON array frame to exit'

	// Normal array frame lifecycle and cap enforcement.
	guard.enter_array(-1, 0)
	guard.record_array_item() or { assert false, 'first item must pass: ${err}' }
	assert guard.array_comma_allowed()
	guard.record_array_item() or { assert false, 'second item must pass: ${err}' }
	assert !guard.array_comma_allowed()
	mut cap_err := ''
	guard.record_array_item() or { cap_err = err.msg() }
	assert cap_err == 'JSON array length cap 2 exceeded'
	guard.exit_array() or { assert false, 'exit active frame must pass: ${err}' }
	assert guard.array_lengths.len == 0

	// Kills parser_cache_splade.v:795 [arith_add] i = close + 1 -> close - 1.
	rendered := format_text_prep_template('Q:{text} | I:{instruction} {{ok}}', 'hello',
		'summarize') or {
		assert false, 'valid template failed: ${err}'
		return
	}
	assert rendered == 'Q:hello | I:summarize {ok}'

	only_text := format_text_prep_template('{text}', 'raw', 'ignored') or {
		assert false, 'single placeholder failed: ${err}'
		return
	}
	assert only_text == 'raw'

	for bad in ['{unknown}', '{text', '{a{b}}', 'x}'] {
		mut bad_err := ''
		_ = format_text_prep_template(bad, 'hi', 'do') or {
			bad_err = err.msg()
			''
		}
		assert bad_err.len > 0, 'expected error for malformed template `${bad}`'
	}
}
