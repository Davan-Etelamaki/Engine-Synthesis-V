module main
// PB-2 per-leg receipt gate (T3 port) — V equivalent of `.scratch/qa/pb2_kit/pb2_check.jq`.
// Input: runs.jsonl on argv[1] (one flat JSON object per line). Emulates jq semantics exactly:
//   - typed record validation via json2.decode[Row]; any unparsable line (incl. blank lines
//     mid-file, which abort jq's `fromjson`) exits 5 like a jq runtime error;
//   - numeric VALUES in output render as the raw input literal normalized jq-style
//     ("1.0"->"1", exponent forms -> plain decimal repr), so display uses byte slices
//     of the line, decoded values drive arithmetic;
//   - null/absent `cos` is a violation and renders `null` (jq short-circuits
//     `(cos==null) or (cos<=0.999)`); null/absent `layer` renders `null` and counts as a
//     distinct value (jq unique includes null);
//   - `loop_passes` display/arith comes from the FIRST leg_meta row only (jq `[…][0]`),
//     even when null — later leg_meta rows never override;
//   - `SUMMARY FAIL` -> STDERR + exit 1 (`halt_error(1)`); `SUMMARY PASS` -> stdout exit 0.
// Selection semantics (verbatim from pb2_check.jq):
//   lc = kind=="layer_cos"; rw = kind=="rewind_event" && forced==true;
//   lp = first kind=="leg_meta" .loop_passes; bad = cos null/absent or <= 0.999;
//   dup = kind=="measurement" rows: group by "arm|seq", cluster by
//         "dt_ms|tok_count|cached_tokens" (display-normalized), sum cluster sizes > 1.
// Exit: 0 PASS (viol==0 && forced_rewinds>0 && loop_passes==3 && dup==0 && lc>0), 1 FAIL, 5 abort.
// Status: UNCERTIFIED — do not wire into gates until the QA parity battery vs
// `jq -R -n -r -f pb2_check.jq` is byte-for-byte on stdout, stderr-presence, and rc-class
// across fixtures + saved real receipts + abort-parity inputs.

import os
import json2
import strconv

struct Row {
	kind          string
	layer         ?f64
	cos           ?f64
	forced        ?bool
	loop_passes   ?i64
	arm           ?string
	seq           ?i64
	dt_ms         ?f64
	tok_count     ?i64
	cached_tokens ?i64
}

struct LC {
mut:
	layer_disp string
	layer_val  f64 // used only for distinct-counting when non-null
	layer_null bool
	cos_disp   string
	cos_val    f64
	cos_null   bool
}

@[noreturn]
fn die(msg string) {
	eprintln('receipt_check: ${msg}')
	exit(5)
}

fn parse_f64_tok(tok string, key string) f64 {
	if !is_num(tok) {
		die('non-numeric token `${tok}` for ${key}')
	}
	return tok.f64()
}

// raw_num_tok: raw JSON token following `"key":` when the value is a bare number
// (delimiter-terminated); none when the key is absent or null-valued. Non-number
// non-null tokens abort (flat receipts always carry numbers at these keys).
fn raw_num_tok(line string, key string) ?string {
	i := line.index('"${key}":') or { return none }
	mut j := i + key.len + 3
	if j >= line.len || is_struct_open(line[j]) {
		die('unexpected token for ${key}')
	}
	s0 := j
	for j < line.len && !is_delim(line[j]) {
		j++
	}
	tok := line[s0..j]
	if tok == 'null' || tok.len == 0 {
		return none
	}
	parse_f64_tok(tok, key)
	return tok
}


// jq_norm: jq 1.7 preserves the RAW text of fixed-notation number literals
// when interpolating them into strings (probed empirically: "1.00" stays "1.00",
// so bit-distinct dt_ms renderings form distinct duplicate-detection groups).
// Exponent-form literals never appear in real receipts (awk %.6f / json.dumps
// fixed range); an unexpected one aborts loudly for jq cross-check rather than
// emulating jq reformat heuristics.
fn jq_norm(tok string) string {
	if tok.contains("e") || tok.contains("E") {
		die("exponent-form number `${tok}` unsupported - cross-check with jq")
	}
	f := parse_f64_tok(tok, "norm") // validity only; value rendered as written
	_ = f
	return tok
}

fn main() {
	args := os.args
	if args.len != 2 {
		eprintln('Usage: receipt_check <runs.jsonl>')
		exit(2)
	}
	text := os.read_file(args[1]) or { die('cannot read `${args[1]}`') }
	lines := text.split_into_lines()

	mut lc   := []LC{}
	mut rw   := 0
	mut lm_seen  := false
	mut lp_null  := true
	mut lp_disp  := 'null'
	mut lp_val   := i64(-1)
	mut groups   := map[string][]string{} // "arm|seq" -> cluster keys

	for ln in lines {
		if ln.len == 0 || ln.trim_space().len == 0 {
			die('blank line: jq fromjson aborts')
		}
		row := json2.decode[Row](ln) or { die('unparsable line: ${ln}') }
		match row.kind {
			'layer_cos' {
				ct := raw_num_tok(ln, 'cos')
				lt := raw_num_tok(ln, 'layer')
				mut e := LC{}
				if ct != none {
					e.cos_null = false
					e.cos_val = row.cos or { parse_f64_tok(ct, 'cos') }
					e.cos_disp = jq_norm(ct)
				} else {
					e.cos_null = true
					e.cos_disp = 'null'
					if row.cos != none {
						e.cos_disp = strconv.ftoa_64(row.cos or { 0 }) // decoder saw what slicer missed
					}
				}
				if lt != none {
					e.layer_null = false
					e.layer_val = row.layer or { parse_f64_tok(lt, 'layer') }
					e.layer_disp = jq_norm(lt)
				} else {
					e.layer_null = true
					e.layer_disp = 'null'
					if row.layer != none {
						e.layer_disp = strconv.ftoa_64(row.layer or { 0 })
					}
				}
				lc << e
			}
			'rewind_event' {
				if row.forced or { false } {
					rw++
				}
			}
			'leg_meta' {
				if !lm_seen {
					lm_seen = true // jq takes [0]: first leg_meta row, even if its value is null
					lp_null = row.loop_passes == none
					if !lp_null {
						lp_val = row.loop_passes or { -1 }
						t := raw_num_tok(ln, 'loop_passes')
						if t != none {
							lp_disp = jq_norm(t)
						} else {
							lp_disp = '${lp_val}'
						}
					}
				}
			}
			'measurement' {
				sqt := raw_num_tok(ln, 'seq')
				mut seqd := 'null'
				if sqt != none {
					seqd = jq_norm(sqt)
				} else if row.seq != none {
					seqd = '${row.seq or { 0 }}'
				}
				armd := row.arm or { 'null' }
				k := armd + '|' + seqd
				vv := disp_or_num(ln, 'dt_ms', row.dt_ms) + '|' + disp_or_num(ln, 'tok_count', row.tok_count) + '|' + disp_or_num(ln, 'cached_tokens', row.cached_tokens)
				mut gv := groups[k]
				gv << vv
				groups[k] = gv
			}
			else {}
		}
	}

	mut dup := 0
	for _, vs in groups {
		mut cnt := map[string]int{}
		for v in vs {
			cnt[v]++
		}
		for _, c in cnt {
			if c > 1 {
				dup += c
			}
		}
	}

	mut bad := []LC{}
	mut distinct := map[f64]bool{}
	mut distinct_null := false
	for e in lc {
		if e.layer_null {
			distinct_null = true
		} else {
			distinct[e.layer_val] = true
		}
		if e.cos_null || e.cos_val <= 0.999 {
			bad << e
		}
	}
	mut dn := distinct.len
	if distinct_null {
		dn++
	}

	if lc.len == 0 {
		println('FAIL no layer_cos records')
	}
	for e in bad {
		println('VIOL layer=${e.layer_disp} cos=${e.cos_disp}')
	}
	println('layers=${lc.len} distinct=${dn} viol=${bad.len} forced_rewinds=${rw} loop_passes=${lp_disp} dup_bitidentical=${dup}')
	if bad.len == 0 && rw > 0 && !lp_null && lp_val == 3 && dup == 0 && lc.len > 0 {
		println('SUMMARY PASS')
		exit(0)
	}
	eprintln('SUMMARY FAIL')
	exit(1)
}

fn is_num(tok string) bool {
	if tok.len == 0 {
		return false
	}
	mut has_digit := false
	for i, b in tok {
		if b >= `0` && b <= `9` {
			has_digit = true
		} else if b == `-` || b == `+` {
			if i != 0 && tok[i - 1] != `e` && tok[i - 1] != `E` {
				return false
			}
		} else if b == `.` {
			if i == 0 || i == tok.len - 1 {
				// ".5" and "5." are not jq-valid number literals
				if !(i == 0 && tok.len > 1 && tok[1] >= `0` && tok[1] <= `9`) {
					return false
				}
			}
		} else if b == `e` || b == `E` {
			if i == 0 || i == tok.len - 1 {
				return false
			}
		} else {
			return false
		}
	}
	return has_digit
}

fn is_struct_open(b u8) bool {
	return b == `{` || b == `[`
}

fn is_delim(b u8) bool {
	return b == `,` || b == `}` || b == `]` || b == `\t` || b == `\r` || b == `\n`
}

fn disp_or_num(line string, key string, val ?f64) string {
	t := raw_num_tok(line, key)
	if t != none {
		return jq_norm(t)
	}
	if val != none {
		return strconv.ftoa_64(val)
	}
	return 'null'
}
