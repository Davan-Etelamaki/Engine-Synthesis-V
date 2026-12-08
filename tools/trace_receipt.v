module main
// trace_receipt.v — V port of the quarantined trace_receipt.py (QA receipt view for
// nsys trace boots: cuda_api_sum / cuda_gpu_kern_sum CSVs -> host-API ms/token
// decomposition vs the pre-registered 1.5 ms/tok bar; advisory only, never grades).
//
// Donor: $ARCHIVE_ROOT/20261208/trace_receipt.py (98 lines,
// sha256 recorded in tools/goldens/trace_receipt/MANIFEST.json; never executed).
//
// Donor-faithful exit semantics (sys.exit(MESSAGE) in CPython prints to stderr and
// exits 1 — the docstring's "2 = bad input, 3 = empty CSV" never actually fires;
// argparse usage errors exit 2):
//   0 = parsed ok (verdict printed)
//   1 = empty csv / missing columns / no rows / token denominator unknown /
//       unreadable or malformed input file or sidecar
//   2 = usage errors (missing positional, bad --tokens int, unknown flag)

import os
import json2
import strconv
import math

const top_n = 15

// byte classes (avoids rune/u8 literal ambiguity in this V version)
const b_quote = u8(34)
const b_comma = u8(44)
const b_nl    = u8(10)
const b_cr    = u8(13)

// rune classes for fmt_name
const r_sp   = 32
const r_tab  = 9
const r_lf   = 10
const r_cr   = 13
const r_lp   = 40 // '('
const r_us   = 95 // '_'
const r_la   = 97 // 'a'
const r_lz   = 122
const r_ua   = 65 // 'A'
const r_uz   = 90
const r_d0   = 48 // '0'
const r_d9   = 57

struct Row {
	name string
	tot  i64
	n    i64
	pct  f64
}

struct CsSum {
mut:
	rows []Row
}

struct Meta {
mut:
	tokens ?f64
}

@[noreturn]
fn die(msg string) {
	eprintln(msg)
	exit(1)
}

@[noreturn]
fn usage_err(msg string) {
	eprintln('usage: trace_receipt.v <prefix>_cuda_api_sum.csv [--tokens N] [--kern CSV...]')
	eprintln('trace_receipt.v: error: ${msg}')
	exit(2)
}

// ---- CSV (quoted fields, doubled-quote escapes, embedded commas/newlines in quotes) ----

fn csv_records(text string) [][]string {
	mut recs := [][]string{}
	mut rec := []string{}
	mut fbuf := []u8{}
	mut in_q := false
	mut i := 0
	for i < text.len {
		c := text[i]
		if in_q {
			if c == b_quote {
				if i + 1 < text.len && text[i + 1] == b_quote {
					fbuf << b_quote
					i += 2
					continue
				}
				in_q = false
				i++
				continue
			}
			fbuf << c
			i++
			continue
		}
		if c == b_quote {
			in_q = true
			i++
			continue
		}
		if c == b_comma {
			rec << fbuf.bytestr()
			fbuf = []u8{}
			i++
			continue
		}
		if c == b_cr {
			// \r\n collapses to one row separator; lone \r also separates (csv-module parity)
			if i + 1 < text.len && text[i + 1] == b_nl {
				i++
			}
			rec << fbuf.bytestr()
			recs << rec.clone()
			rec = []string{}
			fbuf = []u8{}
			i++
			continue
		}
		if c == b_nl {
			rec << fbuf.bytestr()
			recs << rec.clone()
			rec = []string{}
			fbuf = []u8{}
			i++
			continue
		}
		fbuf << c
		i++
	}
	if fbuf.len > 0 || rec.len > 0 {
		rec << fbuf.bytestr()
		recs << rec.clone()
	}
	return recs
}

// strict CPython float() grammar after sign: inf|infinity|nan | digits with at most
// one '.', optional single e/E exponent (digits mandatory around it), underscores
// only between digits. Rejects prefix-parse leniency (e.g. "1.2.3", "12abc").
fn valid_number_grammar(b string) bool {
	mut digits := 0
	mut dots := 0
	mut exp_pos := -1
	for k, ch in b.bytes() {
		if ch >= 48 && ch <= 57 {
			digits += 1
			continue
		}
		if ch == 46 { // '.'
			dots += 1
			if dots > 1 || exp_pos >= 0 {
				return false
			}
			continue
		}
		if ch == 101 || ch == 69 { // e/E
			if exp_pos >= 0 {
				return false
			}
			exp_pos = k
			if k == 0 {
				return false
			}
			continue
		}
		if ch == 43 || ch == 45 { // +/-
			is_after_exp := exp_pos >= 0 && (k == exp_pos + 1 || k == exp_pos + 2)
			if !is_after_exp {
				return false
			}
			continue
		}
		return false
	}
	if digits == 0 {
		return false
	}
	if exp_pos >= 0 {
		// after exponent: optional sign then at least one digit to the end
		mut j := exp_pos + 1
		if j < b.len && (b[j] == 43 || b[j] == 45) {
			j += 1
		}
		mut edigits := 0
		for ; j < b.len; j++ {
			if b[j] < 48 || b[j] > 57 {
				return false
			}
			edigits += 1
		}
		if edigits == 0 {
			return false
		}
	}
	return true
}

// python_float mirrors CPython float(str): outer whitespace ok, underscores between
// digits ok, optional sign, inf/infinity/nan; strict otherwise (no prefix parsing).
fn python_float(raw string) ?f64 {
	s := raw.trim_space()
	if s.len == 0 {
		return none
	}
	mut body := s
	mut sign := 1.0
	if body[0] == 43 { // '+'
		body = body[1..]
	} else if body[0] == 45 { // '-'
		sign = -1.0
		body = body[1..]
	}
	lower := body.to_lower_ascii()
	if lower == 'inf' || lower == 'infinity' {
		return sign * math.inf(+1)
	}
	if lower == 'nan' {
		return math.nan()
	}
	// underscores only between digits (CPython 3.6+ rule: '_1', '1_', '1__0', '1_0.5_0e1_0' ok;
	// adjacency to '.', sign, or string ends rejected)
	for k, ch in body.bytes() {
		if ch == 95 { // '_'
			if k == 0 || k == body.len - 1 {
				return none
			}
			prev_dig := body[k - 1] >= 48 && body[k - 1] <= 57
			next_dig := body[k + 1] >= 48 && body[k + 1] <= 57
			if !prev_dig || !next_dig {
				return none
			}
		}
	}
	clean := body.replace('_', '')
	if !valid_number_grammar(clean) {
		return none
	}
	v := strconv.atof64(clean) or { return none }
	return sign * v
}

fn is_inf_val(v f64) bool {
	return v >= math.inf(+1) || v <= -math.inf(+1)
}

fn load_sum(path string) CsSum {
	if !os.exists(path) {
		die('${path}: cannot open')
	}
	raw := os.read_file(path) or {
		eprintln('${path}: cannot open')
		exit(1)
	}
	recs := csv_records(raw)
	if recs.len == 0 || (recs.len == 1 && recs[0].len == 1 && recs[0][0].len == 0) {
		die('${path}: empty csv')
	}
	hdr := recs[0]
	mut idx := map[string]int{}
	for j, hname in hdr {
		idx[hname] = j
	}
	// want-insertion order preserved (CPython dict literal order)
	mut need := []string{}
	for k in ['Time (%)', 'Total Time (ns)', 'Num Calls'] {
		if !(k in idx.keys()) {
			need << k
		}
	}
	if need.len > 0 {
		mut parts := []string{}
		for k in need {
			need_str := "'" + k + "'"
			parts << need_str
		}
		joined := parts.join(', ')
		list_repr := '[' + joined + ']'
		die('${path}: missing columns ${list_repr} (raw nsy CSV expected)')
	}
	ipct := idx['Time (%)']
	itot := idx['Total Time (ns)']
	inum := idx['Num Calls']
	mut iname := -1
	if 'Name' in idx.keys() {
		iname = idx['Name']
	}
	mut sum := CsSum{}
	for r_i := 1; r_i < recs.len; r_i++ {
		r := recs[r_i]
		// a completely blank trailing record is not a data row
		if r.len == 1 && r[0].len == 0 {
			continue
		}
		if r.len < hdr.len {
			die('${path}: malformed row (missing cell at row ${r_i})')
		}
		tot_s := r[itot]
		n_s := r[inum]
		tot_f := python_float(tot_s) or { continue } // ValueError -> row skipped
		n_f := python_float(n_s) or { continue }
		if tot_f != tot_f || n_f != n_f {
			continue // int(nan) -> ValueError -> skipped
		}
		if is_inf_val(tot_f) || is_inf_val(n_f) {
			die('${path}: cannot convert infinity to int (row ${r_i})')
		}
		tot := i64(tot_f)
		n := i64(n_f)
		pct_cell := if ipct < r.len { r[ipct] } else { '' }
		mut pct := 0.0
		if pct_cell.len > 0 {
			pf := python_float(pct_cell) or {
				eprintln('${path}: bad Time (%) cell (row ${r_i})')
				exit(1)
			}
			pct = pf
		}
		name_cell := if iname >= 0 && iname < r.len { r[iname] } else { '' }
		mut rows_copy := sum.rows.clone()
		rows_copy << Row{
			name: name_cell.trim_space()
			tot:  tot
			n:    n
			pct:  pct
		}
		sum.rows = rows_copy
	}
	return sum
}

fn is_ws(r rune) bool {
	// Python \s = [ \t\n\r\f\v]
	return r == r_sp || r == r_tab || r == r_cr || r == r_lf || r == 11 || r == 12
}

// donor fmt_name: re.match(r'\s*(cuda[A-Za-z]+|[a-zA-Z_0-9]+)\s*\(') then [:60]
fn fmt_name(name string) string {
	runes := name.runes()
	mut i := 0
	for i < runes.len && is_ws(runes[i]) {
		i++
	}
	// cuda[A-Za-z]+ branch: literal 'cuda' + at least one trailing letter
	if i + 4 <= runes.len && runes[i] == 99 && i + 3 < runes.len && runes[i + 1] == 117 && runes[i + 2] == 100 && runes[i + 3] == 97 {
		mut j := i + 4
		mut letters := 0
		for j < runes.len && is_letter(runes[j]) {
			j++
			letters++
		}
		if letters > 0 && paren_after(runes, j) {
			return cut60(rune_slice(name, i, j))
		}
	}
	// [a-zA-Z_0-9]+ branch
	if i < runes.len && (is_letter(runes[i]) || runes[i] == r_us) {
		mut j := i
		for j < runes.len && (is_letter(runes[j]) || is_digit(runes[j]) || runes[j] == r_us) {
			j++
		}
		if paren_after(runes, j) {
			return cut60(rune_slice(name, i, j))
		}
	}
	return cut60(name.trim_space())
}

fn is_letter(r rune) bool {
	return (r >= r_la && r <= r_lz) || (r >= r_ua && r <= r_uz)
}

fn is_digit(r rune) bool {
	return r >= r_d0 && r <= r_d9
}

// after the ident, whitespace then '(' must follow or the re.match fails
fn paren_after(runes []rune, pos int) bool {
	mut j := pos
	for j < runes.len && is_ws(runes[j]) {
		j++
	}
	return j < runes.len && runes[j] == r_lp
}

// byte-valid rune-range slice of the ORIGINAL string (UTF-8 boundaries respected)
fn rune_slice(s string, a int, b int) string {
	mut start := -1
	mut ri := 0
	mut bi := 0
	for bi < s.len {
		if ri == b {
			if start < 0 {
				return ''
			}
			return s[start..bi]
		}
		if ri == a {
			start = bi
		}
		c := s[bi]
		mut w := 1
		if c >= 240 {
			w = 4
		} else if c >= 224 {
			w = 3
		} else if c >= 192 {
			w = 2
		}
		bi += w
		ri++
	}
	if ri >= b {
		if start < 0 {
			return ''
		}
		return s[start..bi]
	}
	if start >= 0 {
		return s[start..bi]
	}
	return ''
}

fn cut60(s string) string {
	mut ri := 0
	mut bi := 0
	for bi < s.len && ri < 60 {
		c := s[bi]
		mut w := 1
		if c >= 240 {
			w = 4
		} else if c >= 224 {
			w = 3
		} else if c >= 192 {
			w = 2
		}
		bi += w
		ri++
	}
	if bi >= s.len {
		return s
	}
	return s[0..bi]
}

fn contains_any(name string, needles []string) bool {
	for nd in needles {
		if name.contains(nd) {
			return true
		}
	}
	return false
}

fn bucket_of(sel []Row, needles []string) (i64, i64) {
	mut ns := i64(0)
	mut cn := i64(0)
	for r in sel {
		if contains_any(r.name, needles) {
			ns += r.tot
			cn += r.n
		}
	}
	return ns, cn
}

// stable descending-by-tot (Python sorted(key=lambda: -r[1]) is stable; ties keep input order)
fn sort_desc(rows []Row) []Row {
	mut out := rows.clone()
	for i := 1; i < out.len; i++ {
		mut j := i
		for j > 0 && out[j - 1].tot < out[j].tot {
			tmp := out[j - 1]
			out[j - 1] = out[j]
			out[j] = tmp
			j--
		}
	}
	return out
}

fn pad_l(s string, w int) string {
	rs := s.runes()
	if rs.len >= w {
		return s
	}
	spacer := ' '.repeat(w - rs.len)
	return spacer + s
}

fn pad_r(s string, w int) string {
	rs := s.runes()
	if rs.len >= w {
		return s
	}
	spacer := ' '.repeat(w - rs.len)
	return s + spacer
}

fn f2(v f64) string {
	return '${v:.2f}'
}

fn f3(v f64) string {
	return '${v:.3f}'
}

fn f1(v f64) string {
	return '${v:.1f}'
}

fn row_line(r Row, tokens int) string {
	ms := f64(r.tot) / 1e6 / f64(tokens)
	ct := f64(r.n) / f64(tokens)
	pct := f2(r.pct)
	mst := f3(ms)
	cts := f1(ct)
	nm := fmt_name(r.name)
	head := '  ' + pad_l(pct, 6) + '%'
	return '${head}  ' + pad_l(mst, 8) + ' ms/tok  ' + pad_l(cts, 7) + ' calls/tok  ' + nm
}

fn main() {
	args := os.args[1..]
	mut api_csv := ''
	mut tokens := 0
	mut tokens_set := false
	mut kerns := []string{}
	mut i := 0
	for i < args.len {
		a := args[i]
		if a == '--tokens' {
			if i + 1 >= args.len {
				usage_err('argument --tokens: expected one argument')
			}
			tv := strconv.atoi(args[i + 1]) or {
				usage_err("argument --tokens: invalid int value: '${args[i + 1]}'")
			}
			tokens = tv
			tokens_set = true
			i += 2
			continue
		}
		if a.starts_with('--tokens=') {
			val := a[9..]
			tv2 := strconv.atoi(val) or {
				usage_err("argument --tokens: invalid int value: '${val}'")
			}
			tokens = tv2
			tokens_set = true
			i++
			continue
		}
		if a == '--kern' {
			mut j := i + 1
			for j < args.len && !args[j].starts_with('--') {
				kx := args[j]
				mut kerns_copy := kerns
				kerns_copy << kx
				kerns = kerns_copy.clone()
				j++
			}
			i = j
			continue
		}
		if a.starts_with('-') && a != '-' {
			usage_err('unrecognized argument: ${a}')
		}
		if api_csv.len > 0 {
			usage_err('unrecognized argument: ${a}')
		}
		api_csv = a
		i++
	}
	if api_csv.len == 0 {
		usage_err('the following arguments are required: api_csv')
	}

	mut dir := '.'
	if idx_sl := api_csv.last_index('/') {
		if idx_sl > 0 {
			dir = api_csv[..idx_sl]
		}
	}
	side := dir + '/trace_meta.json'
	if !tokens_set && os.exists(side) {
		meta_raw := os.read_file(side) or {
			eprintln('${side}: cannot open')
			exit(1)
		}
		meta := json2.decode[Meta](meta_raw) or {
			eprintln('${side}: unparsable json')
			exit(1)
		}
		tokens = int(meta.tokens or { 0.0 })
	}
	if tokens <= 0 {
		die('token denominator unknown: pass --tokens N or leave trace_meta.json beside CSV')
	}

	sum := load_sum(api_csv)
	rows := sum.rows
	if rows.len == 0 {
		die('${api_csv}: no rows')
	}

	launch_needles := ['LaunchKernel', 'LaunchKernelEx', 'LaunchGrid', 'LaunchCooperativeKernel', 'LaunchGenericKernel']
	sync_needles := ['StreamSync', 'DeviceSync', 'EventSynchronize']
	copy_needles := ['Memcpy', 'Memset']
	mgmt_needles := ['Malloc', 'Free']

	launch_ns, launch_n := bucket_of(rows, launch_needles)
	sync_ns, sync_n := bucket_of(rows, sync_needles)
	copy_ns, copy_n := bucket_of(rows, copy_needles)
	mgmt_ns, mgmt_n := bucket_of(rows, mgmt_needles)
	mut all_ns := i64(0)
	mut all_n := i64(0)
	for r in rows {
		all_ns += r.tot
		all_n += r.n
	}

	tk := f64(tokens)
	println('traced tokens: ${tokens}  (all figures ms PER TOKEN)')
	hdr_line := pad_r('bucket', 18) + ' ' + pad_l('ms/tok', 10) + ' ' + pad_l('calls/tok', 8) + ' note'
	println(hdr_line)
	labels := ['launch-family', 'sync', 'copy/set', 'alloc/free', 'ALL host-API']
	notes := ['cudaLaunchKernel/GraphLaunch', 'stream/device/event sync', 'memcpy/memset', 'malloc/free', 'full cuda_api_sum']
	tots := [f64(launch_ns), f64(sync_ns), f64(copy_ns), f64(mgmt_ns), f64(all_ns)]
	cnts := [f64(launch_n), f64(sync_n), f64(copy_n), f64(mgmt_n), f64(all_n)]
	for b in 0..5 {
		ms := tots[b] / 1e6 / tk
		cpt := cnts[b] / tk
		line := pad_r(labels[b], 18) + ' ' + pad_l(f3(ms), 10) + ' ' + pad_l(f1(cpt), 8) + ' ' + notes[b]
		println(line)
	}
	all_ms_f := f64(all_ns) / 1e6 / tk
	all_ms := f3(all_ms_f)
	mut bar_txt := 'below 1.5 ms/tok bar'
	if all_ms_f >= 1.5 {
		bar_txt = 'LAUNCH/HOST-Dominated side of >=1.5 ms/tok bar'
	}
	println('VERDICT(advisory): ALL host-API ${all_ms} ms/token -> ${bar_txt}')

	println('')
	println('top-${top_n} host-API rows by total time:')
	sorted := sort_desc(rows)
	mut shown := 0
	for r in sorted {
		if shown >= top_n {
			break
		}
		println(row_line(r, tokens))
		shown++
	}

	for kc in kerns {
		ksum := load_sum(kc)
		krows := ksum.rows
		mut ktot := i64(0)
		for r in krows {
			ktot += r.tot
		}
		println('')
		kmst := f3(f64(ktot) / 1e6 / tk)
		println('${kc}: GPU-kernel busy ${kmst} ms/token, ${krows.len} distinct kernels')
		ksorted := sort_desc(krows)
		mut kshown := 0
		for r in ksorted {
			if kshown >= 10 {
				break
			}
			println(row_line(r, tokens))
			kshown++
		}
	}
}
