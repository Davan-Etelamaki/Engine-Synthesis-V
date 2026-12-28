// Typed Pass/Warn/Fail preflight check registry, deterministic JSONL smoke replay,
// key-sorted canonical JSON serialization, and structural JSON diff helpers (A2-T21).
module contracts

import json2
import math
import strings

pub enum PreflightStatus {
	pass
	warn
	fail
}

pub struct PreflightCheckResult {
pub:
	name   string
	status PreflightStatus
	detail string
}

pub struct PreflightCheck {
pub:
	name string
	run  fn () PreflightCheckResult @[required]
}

pub struct PreflightReport {
pub:
	ok         bool
	pass_count int
	warn_count int
	fail_count int
	results    []PreflightCheckResult
}

pub const max_preflight_checks = 256

pub struct PreflightRegistry {
mut:
	checks []PreflightCheck
}

pub fn new_preflight_registry() PreflightRegistry {
	return PreflightRegistry{
		checks: []PreflightCheck{}
	}
}

pub fn (mut r PreflightRegistry) register(name string, check_fn fn () PreflightCheckResult) ! {
	if name.trim_space().len == 0 {
		return error('preflight_registry: check name must not be empty')
	}
	if r.checks.len >= max_preflight_checks {
		return error('preflight_registry: check capacity limit (${max_preflight_checks}) exceeded')
	}
	for existing in r.checks {
		if existing.name == name {
			return error('preflight_registry: duplicate check name "${name}"')
		}
	}
	r.checks << PreflightCheck{
		name: name
		run:  check_fn
	}
}

pub fn (r &PreflightRegistry) run_all() PreflightReport {
	mut results := []PreflightCheckResult{cap: r.checks.len}
	mut passes := 0
	mut warns := 0
	mut fails := 0
	for chk in r.checks {
		res := chk.run()
		match res.status {
			.pass { passes++ }
			.warn { warns++ }
			.fail { fails++ }
		}
		results << res
	}
	return PreflightReport{
		ok:         fails == 0
		pass_count: passes
		warn_count: warns
		fail_count: fails
		results:    results
	}
}

pub struct SmokeExpectation {
pub:
	expected_iterations  int
	expected_termination string
}

pub struct SmokeReplayResult {
pub:
	iterations  int
	termination string
	last_state  string
}

// replay_smoke_jsonl validates a deterministic JSONL trace line-by-line against
// expected_iterations (monotone 1..N) and expected_termination (fail-closed).
pub fn replay_smoke_jsonl(jsonl string, exp SmokeExpectation) !SmokeReplayResult {
	if exp.expected_iterations <= 0 {
		return error('smoke_replay: expected_iterations must be > 0')
	}
	if exp.expected_termination.trim_space().len == 0 {
		return error('smoke_replay: expected_termination must not be empty')
	}
	mut iter_count := 0
	mut termination := ''
	mut last_state := ''
	for line_idx, raw_line in jsonl.split_into_lines() {
		line := raw_line.trim_space()
		if line.len == 0 {
			continue
		}
		decoded := json2.decode[json2.Any](line) or {
			return error('smoke_replay: malformed JSONL at line ${line_idx + 1}: ${err}')
		}
		if decoded !is map[string]json2.Any {
			return error('smoke_replay: line ${line_idx + 1} must be a JSON object')
		}
		obj := decoded as map[string]json2.Any
		iter_any := obj['iteration'] or {
			return error('smoke_replay: line ${line_idx + 1} missing "iteration"')
		}
		iter_f := match iter_any {
			i64 { f64(iter_any) }
			int { f64(iter_any) }
			u64 { f64(iter_any) }
			f64 { iter_any }
			else { return error('smoke_replay: line ${line_idx + 1} non-integer "iteration"') }
		}
		if math.is_nan(iter_f) || math.is_inf(iter_f, 0) || math.trunc(iter_f) != iter_f {
			return error('smoke_replay: line ${line_idx + 1} invalid integer "iteration"')
		}
		iter_val := int(iter_f)
		iter_count++
		if iter_val != iter_count {
			return error('smoke_replay: non-monotone iteration ${iter_val} at step ${iter_count}')
		}
		if term_any := obj['termination'] {
			if term_any !is string {
				return error('smoke_replay: line ${line_idx + 1} non-string "termination"')
			}
			termination = term_any as string
		}
		if st_any := obj['state'] {
			last_state = canonicalize_json_any(st_any)!
		}
	}
	if iter_count != exp.expected_iterations {
		return error('smoke_replay: iteration mismatch got=${iter_count} expected=${exp.expected_iterations}')
	}
	if termination != exp.expected_termination {
		return error('smoke_replay: termination mismatch got="${termination}" expected="${exp.expected_termination}"')
	}
	return SmokeReplayResult{
		iterations:  iter_count
		termination: termination
		last_state:  last_state
	}
}

fn canon_escape_str(s string) string {
	mut sb := strings.new_builder(s.len + 2)
	sb.write_u8(`"`)
	hex := '0123456789abcdef'
	for i := 0; i < s.len; i++ {
		c := s[i]
		match c {
			`"` { sb.write_string('\\"') }
			`\\` { sb.write_string('\\\\') }
			`\b` { sb.write_string('\\b') }
			`\f` { sb.write_string('\\f') }
			`\n` { sb.write_string('\\n') }
			`\r` { sb.write_string('\\r') }
			`\t` { sb.write_string('\\t') }
			else {
				if c < 0x20 {
					sb.write_string('\\u00')
					sb.write_u8(hex[(c >> 4) & 0x0f])
					sb.write_u8(hex[c & 0x0f])
				} else {
					sb.write_u8(c)
				}
			}
		}
	}
	sb.write_u8(`"`)
	return sb.str()
}

fn canon_format_f64(v f64) !string {
	if math.is_nan(v) || math.is_inf(v, 0) {
		return error('canonicalize_json: non-finite number not allowed')
	}
	if v == 0.0 {
		// Normalize -0.0 to 0.
		return '0'
	}
	if math.trunc(v) == v && math.abs(v) <= 9007199254740991.0 {
		return '${i64(v)}'
	}
	return json2.encode(v)
}

fn canonicalize_json_any(val json2.Any) !string {
	match val {
		json2.Null {
			return 'null'
		}
		bool {
			return if val { 'true' } else { 'false' }
		}
		string {
			return canon_escape_str(val)
		}
		i64 {
			return '${val}'
		}
		u64 {
			return '${val}'
		}
		int {
			return '${val}'
		}
		i8, i16, i32, u8, u16, u32 {
			return '${val}'
		}
		f64 {
			return canon_format_f64(val)!
		}
		f32 {
			return canon_format_f64(f64(val))!
		}
		[]json2.Any {
			mut sb := strings.new_builder(32)
			sb.write_u8(`[`)
			for i, elem in val {
				if i > 0 {
					sb.write_u8(`,`)
				}
				sb.write_string(canonicalize_json_any(elem)!)
			}
			sb.write_u8(`]`)
			return sb.str()
		}
		map[string]json2.Any {
			mut keys := val.keys()
			keys.sort()
			mut sb := strings.new_builder(64)
			sb.write_u8(`{`)
			for i, k in keys {
				if i > 0 {
					sb.write_u8(`,`)
				}
				sb.write_string(canon_escape_str(k))
				sb.write_u8(`:`)
				sb.write_string(canonicalize_json_any(val[k] or { json2.null })!)
			}
			sb.write_u8(`}`)
			return sb.str()
		}
		else {
			return error('canonicalize_json: unsupported value type')
		}
	}
}

// canonicalize_json parses JSON strictly and emits key-sorted compact canonical JSON
// with -0 normalized to 0.
pub fn canonicalize_json(raw string) !string {
	if raw.trim_space().len == 0 {
		return error('canonicalize_json: empty input')
	}
	decoded := json2.decode[json2.Any](raw) or {
		return error('canonicalize_json: malformed JSON: ${err}')
	}
	return canonicalize_json_any(decoded)!
}

pub struct JsonDiffResult {
pub:
	equal          bool
	canonical_left string
	canonical_right string
	diffs          []string
}

fn collect_structural_diffs(left json2.Any, right json2.Any, path string, mut diffs []string) ! {
	ls := canonicalize_json_any(left)!
	rs := canonicalize_json_any(right)!
	if ls == rs {
		return
	}
	if left is map[string]json2.Any && right is map[string]json2.Any {
		lm := left as map[string]json2.Any
		rm := right as map[string]json2.Any
		mut keys := map[string]bool{}
		for k, _ in lm {
			keys[k] = true
		}
		for k, _ in rm {
			keys[k] = true
		}
		mut sorted := keys.keys()
		sorted.sort()
		for k in sorted {
			child := if path.len > 0 { '${path}.${k}' } else { k }
			if k !in lm {
				diffs << 'added:${child}'
			} else if k !in rm {
				diffs << 'removed:${child}'
			} else {
				collect_structural_diffs(lm[k] or { json2.null }, rm[k] or { json2.null }, child, mut
					diffs)!
			}
		}
		return
	}
	if left is []json2.Any && right is []json2.Any {
		la := left as []json2.Any
		ra := right as []json2.Any
		min_n := if la.len < ra.len { la.len } else { ra.len }
		for i := 0; i < min_n; i++ {
			collect_structural_diffs(la[i], ra[i], '${path}[${i}]', mut diffs)!
		}
		if la.len != ra.len {
			diffs << 'len:${path}:${la.len}!=${ra.len}'
		}
		return
	}
	p := if path.len > 0 { path } else { '<root>' }
	diffs << 'changed:${p}'
}

// structural_json_diff canonicalizes two JSON documents and reports exact
// added/removed/changed/length paths deterministically.
pub fn structural_json_diff(expected_raw string, actual_raw string) !JsonDiffResult {
	el := json2.decode[json2.Any](expected_raw) or {
		return error('structural_json_diff: malformed expected JSON: ${err}')
	}
	ar := json2.decode[json2.Any](actual_raw) or {
		return error('structural_json_diff: malformed actual JSON: ${err}')
	}
	cl := canonicalize_json_any(el)!
	cr := canonicalize_json_any(ar)!
	mut diffs := []string{}
	if cl != cr {
		collect_structural_diffs(el, ar, '', mut diffs)!
	}
	return JsonDiffResult{
		equal:           diffs.len == 0
		canonical_left:  cl
		canonical_right: cr
		diffs:           diffs
	}
}
