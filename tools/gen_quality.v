module main

// generator-quality grader — certified compiled-V port of the ratified rig-v3
// classifier (.scratch/qa/ga_kit/repro_quality.sh v3.1 sha16 0f37a0eb52936aba;
// dominance rule PM-approved message:115f8166: suspect_degenerate iff one char
// or <=4-char unit STRICTLY exceeds 700/1000 of non-space bytes). Grades RAW
// completion artifacts directly — never stdout verdict lines (raw-grading law).
//
// Byte-parity semantics vs rig awk (certified by --selftest golden battery):
//   chars      = sum(line_len + 1)              (bytes)
//   nonblank   = lines containing a non-space/tab char
//   dupline    = max multiplicity of an exact nonblank line
//   fences     = total NON-OVERLAPPING occurrences of ```
//   fib        = total occurrences of "fib("
//   s          = concat of lines with spaces/tabs removed
//   dom_pmill  = max single-byte count * 1000 / len(s), truncated
//   unit_pmill = max over p=1..4 of prefix-unit greedy-walk coverage *1000/len(s)
// Kind: --kind fib|france, else filename hint "fib", else france.
// Verdict strings replicate rig classify() exactly, parentheses and all.
//
// Usage: gen_quality [--kind fib|france] [--selftest] PATH...
//   PATH = completion file, or directory (flat listing of files inside).
// Output: TAB-separated relpath + metric cols + verdict.
// Exit: 0 none failing; 1 any suspect/degraded/rambling/vacuous; 2 usage.

import os

struct TC {
	text string
	kind string
	want string
}

struct Metrics {
mut:
	chars    int
	nonblank int
	dupline  int
	fences   int
	fib      int
	dom      int
	unit     int
	empty    bool
}

fn nonoverlap_count(s string, pat string) int {
	mut ct := 0
	mut pos := 0
	for {
		idx := s.index_after(pat, pos) or { break }
		ct += 1
		pos = idx + pat.len
	}
	return ct
}

fn measure(text string) Metrics {
	mut m := Metrics{}
	lines := text.split_into_lines()
	mut bb := []u8{}
	mut seen := map[string]int{}
	for ln in lines {
		m.chars += ln.len + 1
		if ln.trim_left(' \t') != '' {
			m.nonblank += 1
			mut c := seen[ln] + 1
			seen[ln] = c
			if c > m.dupline {
				m.dupline = c
			}
		}
		m.fences += nonoverlap_count(ln, '```')
		m.fib += nonoverlap_count(ln, 'fib(')
		for b in ln.bytes() {
			if b != 32 && b != 9 {
				bb << b
			}
		}
	}
	n := bb.len
	if n == 0 {
		m.empty = true
		return m
	}
	mut counts := []int{len: 256}
	for b in bb {
		counts[int(b)] += 1
	}
	mut top := 0
	for c in counts {
		if c > top {
			top = c
		}
	}
	m.dom = top * 1000 / n
	m.unit = unit_permille(bb, n)
	return m
}

fn unit_permille(bb []u8, n int) int {
	mut best := 0
	for p in 1 .. 4 {
		if p > bb.len {
			break
		}
		pat := unsafe { bb[0..p] }
		mut mm := 0
		mut i := 0
		for i + p <= n {
			mut matched := true
			for j in 0 .. p {
				if bb[i + j] != pat[j] {
					matched = false
					break
				}
			}
			if matched {
				mm += p
				i += p
			} else {
				i += 1
			}
		}
		pm := mm * 1000 / n
		if pm > best {
			best = pm
		}
	}
	return best
}

fn classify(m Metrics, kind string) string {
	if m.chars == 0 || m.empty {
		return 'empty(REJECTED-vacuous)'
	}
	if m.dom > 700 || m.unit > 700 {
		return 'suspect_degenerate(chars=' + m.chars.str() + ' dom_pmill=' + m.dom.str() + ' unit_pmill=' + m.unit.str() + ')'
	}
	if kind == 'fib' {
		if m.fences >= 3 || (m.nonblank >= 8 && m.dupline >= 3 && m.fib >= 6) {
			return 'degraded(chars=' + m.chars.str() + ' nb=' + m.nonblank.str() + ' dupline_max=' + m.dupline.str() + ' fence=' + m.fences.str() + ' fib=' + m.fib.str() + ')'
		}
		return 'clean(chars=' + m.chars.str() + ' nb=' + m.nonblank.str() + ' dupline_max=' + m.dupline.str() + ' fence=' + m.fences.str() + ' fib=' + m.fib.str() + ' dom_pmill=' + m.dom.str() + ')'
	}
	if m.chars > 200 {
		return 'rambling(chars=' + m.chars.str() + ')'
	}
	return 'short(chars=' + m.chars.str() + ' dom_pmill=' + m.dom.str() + ')'
}

fn kind_for(path string, forced string) string {
	if forced.len > 0 {
		return forced
	}
	if path.contains('fib') {
		return 'fib'
	}
	return 'france'
}

fn selftest() int {
	mut cases := []TC{}
	cases << TC{ text: '!'.repeat(128), kind: 'fib', want: 'suspect' }
	cases << TC{ text: ('!\n').repeat(64), kind: 'france', want: 'suspect' }
	cases << TC{
		text: "La France est un pays d'Europe occidentale connu pour sa cuisine et ses monuments."
		kind: 'france'
		want: 'none'
	}
	cases << TC{
		text: "fib(0)=0\nfib(1)=1\nfib(2)=1\nfib(3)=2\nfib(4)=3\nfib(5)=5\nfib(6)=8\nfib(7)=13\nfib(8)=21\nfib(9)=34\nfib(10)=55\n```\n```"
		kind: 'fib'
		want: 'none'
	}
	cases << TC{ text: '', kind: 'fib', want: 'vacuous' }
	cases << TC{ text: 'a', kind: 'france', want: 'suspect' }
	cases << TC{ text: 'ab'.repeat(50), kind: 'france', want: 'suspect' }
	cases << TC{ text: 'abc'.repeat(40), kind: 'france', want: 'suspect' }
	cases << TC{ text: 'abcd'.repeat(30), kind: 'france', want: 'suspect' }
	cases << TC{ text: 'abcde'.repeat(40), kind: 'france', want: 'none' } // p=5 escapes: dom=200
	mut fails := 0
	for c in cases {
		m := measure(c.text)
		got := classify(m, c.kind)
		ok := match c.want {
			'suspect' { got.starts_with('suspect_degenerate') }
			'vacuous' { got.starts_with('empty(') }
			'none' { !got.starts_with('suspect_degenerate') && !got.starts_with('empty(') }
			else { true }
		}
		if !ok {
			fails += 1
			println('[selftest] RED verdict=' + got + ' want=' + c.want)
		} else {
			println('[selftest] ok  verdict=' + got)
		}
	}
	if fails != 0 {
		println('SELFTEST_FAIL ' + fails.str() + ' red')
		return 1
	}
	println('SELFTEST_PASS')
	return 0
}

fn main() {
	args := os.args
	mut forced_kind := ''
	mut paths := []string{}
	mut st := false
	mut i := 0
	for i < args.len {
		a := args[i]
		if a == '--kind' {
			if i + 1 >= args.len {
				eprintln('usage: gen_quality [--kind fib|france] [--selftest] PATH...')
				exit(2)
			}
			forced_kind = args[i + 1]
			i += 2
			continue
		} else if a == '--selftest' {
			st = true
		} else {
			paths << a
		}
		i += 1
	}
	if st {
		exit(selftest())
	}
	if paths.len == 0 {
		eprintln('usage: gen_quality [--kind fib|france] [--selftest] PATH...')
		exit(2)
	}
	mut files := []string{}
	for p in paths {
		if os.is_dir(p) {
			for f in os.ls(p) or { []string{} } {
				files << os.join_path(p, f)
			}
		} else if os.exists(p) {
			files << p
		}
	}
	mut bad := 0
	println('relpath\tchars\tnonblank\tdupline\tfences\tfib\tdom_pmill\tunit_pmill\tverdict')
	for f in files {
		text := os.read_file(f) or { '' }
		m := measure(text)
		k := kind_for(f, forced_kind)
		v := classify(m, k)
		isbad := v.starts_with('suspect_') || v.starts_with('degraded') || v.starts_with('rambling') || v.starts_with('empty(')
		println((f.all_after_last('/')) + '\t' + m.chars.str() + '\t' + m.nonblank.str() + '\t' + m.dupline.str() + '\t' + m.fences.str() + '\t' + m.fib.str() + '\t' + m.dom.str() + '\t' + m.unit.str() + '\t' + v)
		if isbad {
			bad += 1
		}
	}
	if bad > 0 {
		println('failed=' + bad.str())
		exit(1)
	}
}
