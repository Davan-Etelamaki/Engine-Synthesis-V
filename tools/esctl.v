module main

// esctl — engine-synthesis-v management CLI (compiled V; no Node/Python).
// Hot-applies config and reads live stats from a running engine, mirroring the
// Web console at /admin (both ride the flipping build, task:6e06bc43).
//
// usage: esctl [-u|--url url] [-h host] [-p port] [-k apikey] <cmd>
//  knobs [get | set k=v ...]     live runtime config via /admin/knobs (hot)
//  loop-count [N]                read / set loop_passes via /admin/loop_count (hot)
//  metrics [--json | --watch [secs]] [substring ...]
//                                live /metrics (Prom text or ?format=json);
//                                positional args filter by SERIES NAME in every mode
//  raw <GET|POST> <path> [json]  generic endpoint passthrough
// env: ESV_URL (fallback for -u/--url), ESCTL_API_KEY (fallback for -k). Defaults http://127.0.0.1:8888.

import net.http
import os
import json2
import math
import time
import src.config

struct Ctx {
	base string
mut:
	hdr http.Header
}

@[noreturn]
fn die(msg string) {
	eprintln('esctl: ${msg}')
	exit(1)
}

fn short(body string) string {
	return body.trim_space().replace('\n', ' ')
}

fn (c &Ctx) do(method http.Method, path string, body string) http.Response {
	mut cfg := http.FetchConfig{
		url:    c.base + path
		method: method
		data:   body
		header: c.hdr
	}
	if body.len > 0 {
		cfg.header.add(.content_type, 'application/json')
	}
	resp := http.fetch(cfg) or {
		die('${method.str()} ${c.base}${path}: ${err}')
	}
	return resp
}

fn (c &Ctx) get_or_die(path string) string {
	resp := c.do(.get, path, '')
	if resp.status_code < 200 || resp.status_code >= 300 {
		die('GET ${path} -> ${resp.status_code}: ${short(resp.body)}')
	}
	return resp.body
}

fn (c &Ctx) post_or_die(path string, body string) string {
	resp := c.do(.post, path, body)
	if resp.status_code < 200 || resp.status_code >= 300 {
		die('POST ${path} -> ${resp.status_code}: ${short(resp.body)}')
	}
	return resp.body
}

fn is_numlike(raw string) bool {
	if raw.len == 0 {
		return false
	}
	mut dots := 0
	for i, ch in raw.runes() {
		if ch == `-` && i == 0 {
			continue
		}
		if ch == `.` {
			dots += 1
			continue
		}
		if !(ch >= `0` && ch <= `9`) {
			return false
		}
	}
	return dots <= 1 && raw != '-' && raw != '.'
}

fn typed_value(raw string) json2.Any {
	if raw == 'true' {
		return json2.Any(true)
	}
	if raw == 'false' {
		return json2.Any(false)
	}
	if is_numlike(raw) {
		if raw.contains('.') {
			return json2.Any(raw.f64())
		}
		return json2.Any(raw.i64())
	}
	return json2.Any(raw)
}

fn pretty(body string) string {
	decoded := json2.decode[json2.Any](body) or {
		return body
	}
	return json2.encode(decoded, prettify: true)
}

fn knobs(ctx Ctx, args []string) {
	if args.len == 0 || args[0] == 'get' {
		println(pretty(ctx.get_or_die('/admin/knobs')))
		return
	}
	if args[0] != 'set' {
		die('knobs: expected get|set')
	}
	mut updates := map[string]json2.Any{}
	for kv in args[1..] {
		eq := kv.index('=') or {
			die('knobs set: bad pair `${kv}` (want k=v)')
		}
		updates[kv[..eq]] = typed_value(kv[eq + 1..])
	}
	if updates.len == 0 {
		die('knobs set: no pairs given')
	}
	body := json2.encode(updates)
	println(pretty(ctx.post_or_die('/admin/knobs', body)))
}

fn reallocate(ctx Ctx, args []string) {
	if args.len == 0 {
		die('reallocate: expected one or more k=v pairs (max_batch_size, max_seq_len, total_kv_tokens, vram_reserve_gib)')
	}
	mut payload := map[string]json2.Any{}
	for kv in args {
		eq := kv.index('=') or {
			die('reallocate: bad pair `${kv}` (want k=v)')
		}
		payload[kv[..eq]] = typed_value(kv[eq + 1..])
	}
	body := json2.encode(payload)
	println(pretty(ctx.post_or_die('/admin/reallocate', body)))
}

fn loop_count(ctx Ctx, args []string) {
	if args.len == 0 {
		println(ctx.get_or_die('/admin/loop_count'))
		return
	}
	n := args[0].int()
	if n <= 0 {
		die('loop-count: N must be > 0')
	}
	println(ctx.post_or_die('/admin/loop_count', '{"loop_count":${n}}'))
}

fn is_digits(s string) bool {
	if s.len == 0 {
		return false
	}
	for ch in s.runes() {
		if ch < `0` || ch > `9` {
			return false
		}
	}
	return true
}

// series_name extracts the metric name from a raw Prometheus text line:
// everything before the first '{' (labels) or ' ' (value). Filters match
// series names only, never labels or values — the same semantics the
// --json and --watch paths use (nit: one meaning per filter everywhere).
fn series_name(line string) string {
	mut end := line.len
	for i, ch in line {
		if ch == ` ` || ch == `{` {
			end = i
			break
		}
	}
	return line[..end]
}

fn match_filter(line string, filters []string) bool {
	if filters.len == 0 {
		return true
	}
	for f in filters {
		if line.contains(f) {
			return true
		}
	}
	return false
}

fn parse_sample(text string, mut into map[string]f64) {
	for line in text.split_into_lines() {
		l := line.trim_space()
		if l.len == 0 || l.starts_with('#') {
			continue
		}
		fields := l.split(' ')
		if fields.len >= 2 {
			into[fields[0]] = fields[1].f64()
		}
	}
}

fn metrics(ctx Ctx, args []string) {
	mut watch_secs := 0
	mut json_out := false
	mut filters := []string{}
	mut i := 0
	for i < args.len {
		a := args[i]
		if a == '--json' {
			json_out = true
			i += 1
		} else if a == '--watch' {
			watch_secs = 2
			i += 1
			if i < args.len && is_digits(args[i]) {
				watch_secs = args[i].int()
				i += 1
			}
			if watch_secs <= 0 {
				die('--watch seconds must be > 0')
			}
		} else {
			filters << a
			i += 1
		}
	}
	path := if json_out {
		'/metrics?format=json'
	} else {
		'/metrics'
	}
	if watch_secs == 0 {
		text := ctx.get_or_die(path)
		if json_out {
			// Series-name filtering in JSON mode too: one meaning per filter.
			vals := json2.decode[map[string]f64](text) or { map[string]f64{} }
			if vals.len == 0 {
				println(pretty(text)) // unexpected shape — honest passthrough
			} else {
				mut kept := map[string]f64{}
				for name, val in vals {
					if match_filter(name, filters) {
						kept[name] = val
					}
				}
				println(pretty(json2.encode(kept)))
			}
		} else {
			for line in text.split_into_lines() {
				l := line.trim_space()
				if l.len > 0 && !l.starts_with('#') && match_filter(series_name(l), filters) {
					println(l)
				}
			}
		}
		return
	}
	mut prev := map[string]f64{}
	for {
		text := ctx.get_or_die(path)
		mut cur := map[string]f64{}
		parse_sample(text, mut cur)
		now := time.now().as_utc()
		ts := '${now.hour:02d}:${now.minute:02d}:${now.second:02d}'
		mut shown := 0
		for name, val in cur {
			if !match_filter(name, filters) {
				continue
			}
			old := prev[name] or { val }
			delta := val - old
			rate := delta / f64(watch_secs)
			println('${ts} ${name} ${val}  Δ${delta:+.3f} (${rate:+.3f}/s)')
			shown += 1
		}
		if shown == 0 {
			println('${ts} (no series matched)')
		}
		prev = cur.clone()
		time.sleep(watch_secs * time.second)
	}
}

fn bench(ctx Ctx, args []string) {
	body := ctx.get_or_die('/admin/benchmark')
	if args.len > 0 && args[0] == '--json' {
		println(pretty(body))
		return
	}
	root := (json2.decode[json2.Any](body) or {
		die('bench: invalid JSON response')
	}).as_map()
	fnum := fn [root] (k string) f64 {
		if v := root[k] {
			return v.f64()
		}
		return 0.0
	}
	inum := fn [root] (k string) i64 {
		if v := root[k] {
			return v.i64()
		}
		return 0
	}
	bval := fn [root] (k string) bool {
		if v := root[k] {
			return v.bool()
		}
		return false
	}
	println('=== Benchmark Summary (epoch ${inum('epoch')}) ===')
	println('  Last Prefill : ${fnum('last_prefill_tps'):8.2f} tok/s  (${inum('last_prefill_tokens')} tok in ${fnum('last_prefill_ms'):.2f} ms)')
	println('  Last Decode  : ${fnum('last_decode_tps'):8.2f} tok/s  (${inum('last_decode_tokens')} tok in ${fnum('last_decode_ms'):.2f} ms)')
	println('  Last TTFT    : ${fnum('last_ttft_ms'):8.2f} ms     (avg ${fnum('avg_ttft_ms'):.2f} ms over ${inum('requests_total')} reqs)')
	println('  Avg Decode   : ${fnum('avg_decode_tps'):8.2f} tok/s  (total ${inum('completion_tokens_total')} completion / ${inum('prompt_tokens_total')} prompt tok)')
	println('--- Active Knobs ---')
	println('  photon_enabled=${bval('photon_enabled')}  ev_draft_enabled=${bval('ev_draft_enabled')}  draft_tokens=${inum('draft_tokens')}  total_kv_tokens=${inum('total_kv_tokens')}  profile_stages=${bval('profile_stages')}')
	if bval('stage_profiling_enabled') {
		println('--- Stage Breakdown (ms) ---')
		if st_any := root['stages'] {
			st := st_any.as_map()
			stage_keys := ['ple_ms', 'gr_mix_ms', 'gdn_proj_ms', 'gdn_recur_ms', 'qsa_proj_ms',
				'qsa_attn_ms', 'moe_route_ms', 'moe_experts_ms', 'shared_expert_ms', 'lm_head_sample_ms']
			mut total := 0.0
			for sk in stage_keys {
				sv := if v := st[sk] { v.f64() } else { 0.0 }
				total += sv
				println('  ${sk:-18s} ${sv:8.3f} ms')
			}
			println('  ${'total':-18s} ${total:8.3f} ms')
		}
	} else {
		println('--- Stage Breakdown --- (disabled; enable via ESV_PROFILE_STAGES=1 or esctl knobs set profile_stages=true)')
	}
}

fn checked_mul_i64(a i64, b i64) !i64 {
	max_i64 := i64(0x7fffffffffffffff)
	if a < 0 || b < 0 {
		return error('negative operand in checked_mul_i64')
	}
	if a > 0 && b > max_i64 / a {
		return error('i64 multiplication overflow: ${a} * ${b}')
	}
	return a * b
}

fn checked_add_i64(a i64, b i64) !i64 {
	max_i64 := i64(0x7fffffffffffffff)
	if a < 0 || b < 0 {
		return error('negative operand in checked_add_i64')
	}
	if b > max_i64 - a {
		return error('i64 addition overflow: ${a} + ${b}')
	}
	return a + b
}

fn validate_handoff_manifest_json(raw string) !int {
	decoded := json2.decode[json2.Any](raw) or {
		return error('malformed handoff manifest JSON: ${err}')
	}
	root := decoded.as_map()
	if root.len == 0 {
		return error('handoff manifest must be a non-empty JSON object')
	}
	if scale_any := root['scale'] {
		sv := scale_any.f64()
		if math.is_nan(sv) || math.is_inf(sv, 0) {
			return error('non-finite scale value')
		}
	}
	frame_bytes := if fb := root['frame_bytes'] { fb.i64() } else { return error('missing frame_bytes') }
	actual_bytes := if ab := root['actual_bytes'] { ab.i64() } else { return error('missing actual_bytes') }
	if frame_bytes < 0 || actual_bytes < frame_bytes {
		return error('truncated handoff frame: actual_bytes=${actual_bytes} < frame_bytes=${frame_bytes}')
	}
	tensors_any := root['tensors'] or { return error('missing tensors array') }
	tensors := tensors_any.as_array()
	if tensors.len == 0 {
		return error('handoff manifest contains 0 tensors')
	}
	mut total_expected := i64(0)
	for ti, t_any in tensors {
		tm := t_any.as_map()
		name := (tm['name'] or { return error('tensor[${ti}] missing name') }).str()
		if name.len == 0 {
			return error('tensor[${ti}] empty name')
		}
		dtype := (tm['dtype'] or { return error('tensor[${ti}] missing dtype') }).str()
		elem_bytes := match dtype {
			'f32', 'i32' { i64(4) }
			'f16', 'bf16', 'i16' { i64(2) }
			'u8', 'i8', 'fp8' { i64(1) }
			else { return error('tensor[${ti}] (${name}) unsupported dtype: ${dtype}') }
		}
		shape_any := tm['shape'] or { return error('tensor[${ti}] (${name}) missing shape') }
		shape := shape_any.as_array()
		if shape.len == 0 {
			return error('tensor[${ti}] (${name}) empty shape')
		}
		mut elems := i64(1)
		for dim_any in shape {
			d := dim_any.i64()
			if d <= 0 {
				return error('tensor[${ti}] (${name}) non-positive dim: ${d}')
			}
			elems = checked_mul_i64(elems, d) or {
				return error('tensor[${ti}] (${name}) shape overflow: ${err}')
			}
		}
		expected_nbytes := checked_mul_i64(elems, elem_bytes) or {
			return error('tensor[${ti}] (${name}) byte-size overflow: ${err}')
		}
		declared_nbytes := (tm['nbytes'] or { return error('tensor[${ti}] (${name}) missing nbytes') }).i64()
		if declared_nbytes != expected_nbytes {
			return error('tensor[${ti}] (${name}) nbytes mismatch: declared=${declared_nbytes} expected=${expected_nbytes}')
		}
		total_expected = checked_add_i64(total_expected, declared_nbytes) or {
			return error('tensor[${ti}] (${name}) total payload overflow: ${err}')
		}
	}
	if total_expected > frame_bytes {
		return error('tensor payload total=${total_expected} exceeds frame_bytes=${frame_bytes}')
	}
	return tensors.len
}

fn validate_handoff_cmd(args []string) {
	if args.len != 1 {
		die('validate-handoff: expected <manifest.json>')
	}
	raw := os.read_file(args[0]) or {
		die('validate-handoff: cannot read ${args[0]}: ${err}')
	}
	n := validate_handoff_manifest_json(raw) or {
		die('validate-handoff: ${err}')
	}
	println('[PASS] validate-handoff: ${n} tensor(s) validated (zero-GPU)')
}

fn export_schema_cmd(args []string) {
	if args.len > 1 {
		die('export-schema: expected optional [output_path]')
	}
	schema := config.export_config_json_schema()
	if args.len == 1 {
		tmp := '${args[0]}.tmp.${os.getpid()}'
		os.write_file(tmp, schema + '\n') or {
			die('export-schema: failed writing ${tmp}: ${err}')
		}
		os.mv(tmp, args[0]) or {
			os.rm(tmp) or {
				eprintln('esctl: export-schema: failed removing temp file ${tmp}: ${err}')
			}
			die('export-schema: failed moving ${tmp} to ${args[0]}: ${err}')
		}
		return
	}
	println(schema)
}

fn usage() {
	println('esctl — engine-synthesis-v admin CLI\n' +
		'usage: esctl [-u|--url url] [-h host] [-p port] [-k key] <cmd>\n' +
		'  knobs [get | set k=v ...]   live runtime config (hot, no restart; e.g. sysmem_kv_mb, ev_draft_enabled, photon_enabled, profile_stages, sloweave_target_itl_ms)\n' +
		'  reallocate k=v ...          drain & resize KV/GDN arenas (max_batch_size, max_seq_len, total_kv_tokens, vram_reserve_gib)\n' +
		'  loop-count [N]              read/set loop_passes (hot)\n' +
		'  bench [--json]              live benchmark & stage telemetry via /admin/benchmark\n' +
		'  metrics [--json | --watch [secs]] [substring ...]\n' +
		'  export-schema [out.json]    export canonical RuntimeConfig JSON Schema (offline)\n' +
		'  validate-handoff <manifest> zero-GPU KV/radix/session manifest validator\n' +
		'  raw <GET|POST> <path> [json-body]\n' +
		'env: ESV_URL (fallback for -u/--url), ESCTL_API_KEY (fallback for -k); defaults http://127.0.0.1:8888')
}

fn main() {
	args := os.args[1..]
	mut url := os.getenv('ESV_URL').trim_space()
	mut url_from_flag := false
	mut host := '127.0.0.1'
	mut port := '8888'
	mut key := os.getenv('ESCTL_API_KEY')
	mut rest := []string{}
	mut i := 0
	for i < args.len {
		a := args[i]
		if a == '--url' || a == '-u' {
			if i + 1 >= args.len {
				die('${a} requires a URL argument')
			}
			url = args[i + 1].trim_space()
			url_from_flag = true
			i += 2
		} else if a.starts_with('--url=') {
			url = a.all_after('--url=').trim_space()
			url_from_flag = true
			i += 1
		} else if a == '-h' && i + 1 < args.len {
			host = args[i + 1]
			if !url_from_flag {
				url = ''
			}
			i += 2
		} else if a == '-p' && i + 1 < args.len {
			port = args[i + 1]
			if !url_from_flag {
				url = ''
			}
			i += 2
		} else if a == '-k' && i + 1 < args.len {
			key = args[i + 1]
			i += 2
		} else if a == 'help' || a == '--help' {
			usage()
			exit(0)
		} else {
			rest << args[i..]
			break
		}
	}
	if rest.len == 0 {
		usage()
		exit(1)
	}
	mut hdr := http.Header{}
	if key.len > 0 {
		hdr.add(.authorization, 'Bearer ${key}')
	}
	base := if url.len > 0 {
		url.trim_right('/')
	} else {
		'http://${host}:${port}'
	}
	mut ctx := Ctx{
		base: base
		hdr:  hdr
	}
	cmd := rest[0]
	sub := rest[1..].clone()
	match cmd {
		'knobs' { knobs(ctx, sub) }
		'reallocate' { reallocate(ctx, sub) }
		'loop-count', 'loop_count' { loop_count(ctx, sub) }
		'bench' { bench(ctx, sub) }
		'metrics' { metrics(ctx, sub) }
		'export-schema' { export_schema_cmd(sub) }
		'validate-handoff' { validate_handoff_cmd(sub) }
		'raw' {
			if sub.len < 2 {
				die('raw needs: GET|POST path [json]')
			}
			verb := sub[0].to_upper()
			body := if sub.len > 2 { sub[2] } else { '' }
			if verb == 'POST' {
				println(ctx.post_or_die(sub[1], body))
			} else if verb == 'GET' {
				println(ctx.get_or_die(sub[1]))
			} else {
				die('raw verb must be GET|POST')
			}
		}
		else {
			die("unknown cmd '${cmd}' (--help)")
		}
	}
}
