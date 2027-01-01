module exlr8

// EXLR8 release manifest parser/validator (upstream FORMAT.md
// "manifests/exlr8-manifest-NAME.json" and "Manifest safetensors").
// Scope: width tokens (kK / native store names), per-layer width plans,
// dense override + multi-width selection, requires capability gate, JSON and
// packed safetensors manifests, strict fail-closed validation.

import json2
import loader.manifest
import math
import os

pub const exlr8_manifest_v2_format = 'exlr8-v2-manifest'
pub const exlr8_manifest_v4_format = 'exlr8-v4-manifest'

pub struct Exlr8Width {
pub:
	token    string // canonical width name e.g. k4p5, or native store name
	k        f32
	is_store bool
	store    string
}

pub struct Exlr8Requires {
pub:
	trellis []string // "<width name> <codebook>"
	stores  []string
	mixing  string
}

pub struct Exlr8EngineCaps {
pub:
	trellis_pairs []string
	stores        []string
	mixing        []string
}

pub struct Exlr8LayerPlan {
pub:
	gate        [][]string // [E][U] width tokens
	up          [][]string
	down        []string // [E]
	shared_gate []string // [U]
	shared_up   []string
	shared_down string
}

pub struct Exlr8QhealTensor {
pub:
	full_name string
	scope     string
	stored    string
	layer     int
	dtype     string
	shape     []i64
	data      []u8
}

pub struct Exlr8Manifest {
pub mut:
	root              string
	path              string
	format            string
	name              string
	version           string
	set_id            string
	rule              string
	mtp_layer         string
	layers            map[string]Exlr8LayerPlan
	dense_overrides   []string
	dense_layers      map[string]map[string]string
	requires          Exlr8Requires
	from_safetensors  bool
	bundled_slices    bool
	raw_manifest_json string
	qheal             map[string]Exlr8QhealTensor
}

// exlr8_width_token_from_number canonicalizes a JSON K number to kK.
fn exlr8_width_token_from_number(k f64) !string {
	if math.is_nan(k) || math.is_inf(k, 0) {
		return error('EXLR8 width K is non-finite')
	}
	scaled := i64(math.round(k * 100.0))
	if f64(scaled) / 100.0 != k {
		return error('EXLR8 width K${k} is not a supported width')
	}
	return match scaled {
		50 { 'k0p5' }
		75 { 'k0p75' }
		100 { 'k1' }
		125 { 'k1p25' }
		150 { 'k1p5' }
		200 { 'k2' }
		250 { 'k2p5' }
		300 { 'k3' }
		350 { 'k3p5' }
		400 { 'k4' }
		450 { 'k4p5' }
		500 { 'k5' }
		550 { 'k5p5' }
		600 { 'k6' }
		else { return error('EXLR8 width K${k} is not a supported width') }
	}
}

// exlr8_width_token_to_k parses a canonical width name (k4, k4p5, k0p75).
fn exlr8_width_token_to_k(tok string) !f32 {
	if tok.len < 2 || tok[0] != u8(`k`) {
		return error('EXLR8 width name ${tok} must start with k')
	}
	mut int_part := ''
	mut frac_part := ''
	mut seen_p := false
	for i in 1 .. tok.len {
		c := tok[i]
		if c == u8(`p`) {
			if seen_p {
				return error('EXLR8 width name ${tok} has two decimal points')
			}
			seen_p = true
			continue
		}
		if c < u8(`0`) || c > u8(`9`) {
			return error('EXLR8 width name ${tok} has an invalid digit')
		}
		if seen_p {
			frac_part += tok[i..i + 1]
		} else {
			int_part += tok[i..i + 1]
		}
	}
	if int_part.len == 0 {
		return error('EXLR8 width name ${tok} has no digits')
	}
	if seen_p && frac_part.len == 0 {
		return error('EXLR8 width name ${tok} has no fractional digits')
	}
	k := if seen_p { '${int_part}.${frac_part}'.f64() } else { int_part.f64() }
	if math.is_nan(k) || math.is_inf(k, 0) {
		return error('EXLR8 width name ${tok} is not finite')
	}
	canonical := exlr8_width_token_from_number(k)!
	if canonical != tok {
		return error('EXLR8 width name ${tok} is not canonical (expected ${canonical})')
	}
	return f32(k)
}

// exlr8_parse_width_token parses a manifest width token: a kK name or a
// supported native store name.
fn exlr8_parse_width_token(tok string) !Exlr8Width {
	if tok.len == 0 {
		return error('EXLR8 width token is empty')
	}
	if tok.starts_with('k') {
		k := exlr8_width_token_to_k(tok)!
		return Exlr8Width{
			token:    tok
			k:        k
			is_store: false
			store:    ''
		}
	}
	if !exlr8_native_store_known(tok) {
		return error('EXLR8 width token ${tok} is not a kK name or supported native store')
	}
	return Exlr8Width{
		token:    tok
		k:        f32(0)
		is_store: true
		store:    tok
	}
}

// exlr8_codebook_width_ok reports whether codebook cb has width K.
fn exlr8_codebook_width_ok(k f32, cb string) bool {
	exlr8_check_width_k(k, cb) or {
		eprintln('[loader] WARN: exlr8_codebook_width_ok k=${k} cb=${cb}: ${err}')
		return false
	}
	return true
}

// exlr8_engine_caps_full returns the complete codebook/store/mixing capability
// set this engine serves.
fn exlr8_engine_caps_full() Exlr8EngineCaps {
	mut pairs := []string{}
	codebooks := ['mcg', 'mul1', 'pmcgx', 'pmul1x', 'q7x', 'mcg-f16', 'mul1-f16', 'pmcgx-f16', 'pmul1x-f16']
	for cb in codebooks {
		for scaled in [50, 75, 100, 125, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600] {
			k := f64(scaled) / 100.0
			tok := exlr8_width_token_from_number(k) or {
				eprintln('[loader] WARN: exlr8_engine_caps_full width=${k}: ${err}')
				continue
			}
			if exlr8_codebook_width_ok(f32(k), cb) {
				pairs << '${tok} ${cb}'
			}
		}
	}
	pairs.sort()
	return Exlr8EngineCaps{
		trellis_pairs: pairs
		stores:        ['fp8b32', 'mxfp4']
		mixing:        ['none', 'width', 'expert']
	}
}

fn exlr8_json_obj(v json2.Any, ctx string) !map[string]json2.Any {
	match v {
		map[string]json2.Any { return v }
		else { return error('EXLR8 ${ctx}: expected JSON object') }
	}
}

fn exlr8_json_arr(v json2.Any, ctx string) ![]json2.Any {
	match v {
		[]json2.Any { return v }
		else { return error('EXLR8 ${ctx}: expected JSON array') }
	}
}

fn exlr8_json_str(v json2.Any, ctx string) !string {
	match v {
		string { return v }
		else { return error('EXLR8 ${ctx}: expected string') }
	}
}

fn exlr8_json_num(v json2.Any, ctx string) !f64 {
	match v {
		f64 { return v }
		f32 { return f64(v) }
		i8 { return f64(v) }
		i16 { return f64(v) }
		int { return f64(v) }
		i64 { return f64(v) }
		u8 { return f64(v) }
		u16 { return f64(v) }
		u32 { return f64(v) }
		u64 { return f64(v) }
		else { return error('EXLR8 ${ctx}: expected number') }
	}
}

fn exlr8_opt_str(m map[string]json2.Any, key string, ctx string) !string {
	if key !in m {
		return ''
	}
	return exlr8_json_str(m[key] or { return error('EXLR8 ${ctx}: missing field ${key}') }, '${ctx}.${key}')!
}

fn exlr8_parse_width_value(v json2.Any, ctx string) !string {
	match v {
		string {
			tok := exlr8_parse_width_token(v)!
			return tok.token
		}
		else {
			k := exlr8_json_num(v, ctx)!
			return exlr8_width_token_from_number(k)!
		}
	}
}

fn exlr8_parse_width_matrix(v json2.Any, ctx string) ![][]string {
	arr := exlr8_json_arr(v, ctx)!
	mut out := [][]string{cap: arr.len}
	for i, rowv in arr {
		rowarr := exlr8_json_arr(rowv, '${ctx}[${i}]')!
		mut row := []string{cap: rowarr.len}
		for j, cell in rowarr {
			row << exlr8_parse_width_value(cell, '${ctx}[${i}][${j}]')!
		}
		out << row
	}
	return out
}

fn exlr8_parse_layer_key(key string) !int {
	if key.len == 0 {
		return error('EXLR8 manifest layer key is empty')
	}
	for i in 0 .. key.len {
		if key[i] < u8(`0`) || key[i] > u8(`9`) {
			return error('EXLR8 manifest layer key ${key} is not a non-negative integer')
		}
	}
	if key.len > 1 && key[0] == u8(`0`) {
		return error('EXLR8 manifest layer key ${key} has a leading zero')
	}
	v := key.i64()
	if v < 0 || v > 1000000 {
		return error('EXLR8 manifest layer key ${key} is out of range')
	}
	return int(v)
}

fn exlr8_parse_layer_plan(v json2.Any, key string) !Exlr8LayerPlan {
	ctx := 'layers[${key}]'
	obj := exlr8_json_obj(v, ctx)!
	for k, _ in obj {
		if k !in ['gate', 'up', 'down', 'shared'] {
			return error('EXLR8 ${ctx}: unknown key ${k}')
		}
	}
	for req in ['gate', 'up', 'down', 'shared'] {
		if req !in obj {
			return error('EXLR8 ${ctx}: missing required field ${req}')
		}
	}
	gate := exlr8_parse_width_matrix(obj['gate'] or { return error('EXLR8 ${ctx}: missing gate') }, '${ctx}.gate')!
	up := exlr8_parse_width_matrix(obj['up'] or { return error('EXLR8 ${ctx}: missing up') }, '${ctx}.up')!
	if gate.len == 0 {
		return error('EXLR8 ${ctx}.gate has no experts')
	}
	if gate.len != up.len {
		return error('EXLR8 ${ctx}: gate has ${gate.len} experts, up has ${up.len}')
	}
	u := gate[0].len
	if u == 0 {
		return error('EXLR8 ${ctx}.gate has no units')
	}
	for e in 0 .. gate.len {
		if gate[e].len != u || up[e].len != u {
			return error('EXLR8 ${ctx}: expert ${e} width row is not ${u} units')
		}
	}
	down_arr := exlr8_json_arr(obj['down'] or { return error('EXLR8 ${ctx}: missing down') }, '${ctx}.down')!
	if down_arr.len != gate.len {
		return error('EXLR8 ${ctx}.down has ${down_arr.len} experts, gate has ${gate.len}')
	}
	mut down := []string{cap: down_arr.len}
	for e, dv in down_arr {
		down << exlr8_parse_width_value(dv, '${ctx}.down[${e}]')!
	}
	sh_obj := exlr8_json_obj(obj['shared'] or { return error('EXLR8 ${ctx}: missing shared') }, '${ctx}.shared')!
	for k, _ in sh_obj {
		if k !in ['gate', 'up', 'down'] {
			return error('EXLR8 ${ctx}.shared: unknown key ${k}')
		}
	}
	for req in ['gate', 'up', 'down'] {
		if req !in sh_obj {
			return error('EXLR8 ${ctx}.shared: missing required field ${req}')
		}
	}
	sh_gate_arr := exlr8_json_arr(sh_obj['gate'] or { return error('EXLR8 ${ctx}: missing shared gate') }, '${ctx}.shared.gate')!
	if sh_gate_arr.len != u {
		return error('EXLR8 ${ctx}.shared.gate has ${sh_gate_arr.len} units, expected ${u}')
	}
	sh_up_arr := exlr8_json_arr(sh_obj['up'] or { return error('EXLR8 ${ctx}: missing shared up') }, '${ctx}.shared.up')!
	if sh_up_arr.len != u {
		return error('EXLR8 ${ctx}.shared.up has ${sh_up_arr.len} units, expected ${u}')
	}
	mut sh_gate := []string{cap: u}
	mut sh_up := []string{cap: u}
	for i in 0 .. u {
		sh_gate << exlr8_parse_width_value(sh_gate_arr[i], '${ctx}.shared.gate[${i}]')!
		sh_up << exlr8_parse_width_value(sh_up_arr[i], '${ctx}.shared.up[${i}]')!
	}
	sh_down := exlr8_parse_width_value(sh_obj['down'] or { return error('EXLR8 ${ctx}: missing shared down') }, '${ctx}.shared.down')!
	return Exlr8LayerPlan{
		gate:        gate
		up:          up
		down:        down
		shared_gate: sh_gate
		shared_up:   sh_up
		shared_down: sh_down
	}
}

fn exlr8_check_dense_override_name(name string) ! {
	if name.len == 0 {
		return error('EXLR8 dense override name is empty')
	}
	c0 := name[0]
	valid0 := (c0 >= u8(`A`) && c0 <= u8(`Z`)) || (c0 >= u8(`a`) && c0 <= u8(`z`))
		|| (c0 >= u8(`0`) && c0 <= u8(`9`))
	if !valid0 {
		return error('EXLR8 dense override name ${name} must start with an alphanumeric character')
	}
	for i in 1 .. name.len {
		c := name[i]
		valid := (c >= u8(`A`) && c <= u8(`Z`)) || (c >= u8(`a`) && c <= u8(`z`))
			|| (c >= u8(`0`) && c <= u8(`9`)) || c == u8(`.`) || c == u8(`_`) || c == u8(`-`)
		if !valid {
			return error('EXLR8 dense override name ${name} has invalid character ${c}')
		}
	}
	if name.contains('..') || name == '.' {
		return error('EXLR8 dense override name ${name} is not a safe path segment')
	}
}

fn exlr8_parse_dense_override_list(v json2.Any, ctx string) ![]string {
	arr := exlr8_json_arr(v, ctx)!
	mut out := []string{cap: arr.len}
	mut seen := map[string]bool{}
	for i, item in arr {
		name := exlr8_json_str(item, '${ctx}[${i}]')!
		exlr8_check_dense_override_name(name)!
		if name in seen {
			return error('EXLR8 ${ctx}: duplicate dense override ${name}')
		}
		seen[name] = true
		out << name
	}
	return out
}

fn exlr8_parse_dense_field(v json2.Any, ctx string) !( []string, map[string]map[string]string ) {
	mut overrides := []string{}
	mut layers := map[string]map[string]string{}
	match v {
		[]json2.Any {
			overrides = exlr8_parse_dense_override_list(v, ctx)!
		}
		map[string]json2.Any {
			for k, item in v {
				if k == 'overrides' {
					overrides = exlr8_parse_dense_override_list(item, '${ctx}.overrides')!
				} else {
					layer_id := exlr8_parse_layer_key(k)!
					sel_map := exlr8_json_obj(item, '${ctx}[${k}]')!
					mut sel := map[string]string{}
					for stored, wv in sel_map {
						if stored.len == 0 {
							return error('EXLR8 ${ctx}[${k}]: empty stored matrix name')
						}
						sel[stored] = exlr8_parse_width_value(wv, '${ctx}[${k}][${stored}]')!
					}
					layers[layer_id.str()] = sel
				}
			}
		}
		else {
			return error('EXLR8 manifest ${ctx}: must be an array of override names or an object')
		}
	}
	return overrides, layers
}

fn exlr8_parse_requires(v json2.Any, ctx string) !Exlr8Requires {
	obj := exlr8_json_obj(v, ctx)!
	for k, _ in obj {
		if k !in ['trellis', 'stores', 'mixing'] {
			return error('EXLR8 ${ctx}: unknown key ${k}')
		}
	}
	if 'trellis' !in obj || 'stores' !in obj || 'mixing' !in obj {
		return error('EXLR8 ${ctx}: requires needs trellis, stores and mixing')
	}
	t_arr := exlr8_json_arr(obj['trellis'] or { return error('EXLR8 ${ctx}: missing trellis') }, '${ctx}.trellis')!
	mut trellis := []string{cap: t_arr.len}
	for i, item in t_arr {
		s := exlr8_json_str(item, '${ctx}.trellis[${i}]')!
		exlr8_validate_trellis_requirement(s) or {
			return error('EXLR8 ${ctx}.trellis[${i}]: ${err}')
		}
		trellis << s
	}
	s_arr := exlr8_json_arr(obj['stores'] or { return error('EXLR8 ${ctx}: missing stores') }, '${ctx}.stores')!
	mut stores := []string{cap: s_arr.len}
	for i, item in s_arr {
		st := exlr8_json_str(item, '${ctx}.stores[${i}]')!
		if !exlr8_native_store_known(st) {
			return error('EXLR8 ${ctx}.stores[${i}]: store ${st} is not supported')
		}
		stores << st
	}
	mixing := exlr8_json_str(obj['mixing'] or { return error('EXLR8 ${ctx}: missing mixing') }, '${ctx}.mixing')!
	if !exlr8_is_mixing_level(mixing) {
		return error('EXLR8 ${ctx}.mixing: ${mixing} is not one of none, width, expert')
	}
	return Exlr8Requires{
		trellis: trellis
		stores:  stores
		mixing:  mixing
	}
}

// exlr8_manifest_requires_validate refuses a manifest whose requires names a
// width, codebook, store or mixing level outside caps.
fn exlr8_manifest_requires_validate(m &Exlr8Manifest, caps Exlr8EngineCaps) ! {
	if m.format == exlr8_manifest_v2_format {
		return
	}
	if m.format != exlr8_manifest_v4_format {
		return error('EXLR8 manifest format ${m.format} is not exlr8-v2-manifest or exlr8-v4-manifest')
	}
	if m.requires.mixing.len == 0 {
		return error('EXLR8 v4 manifest has no requires')
	}
	for item in m.requires.trellis {
		if item !in caps.trellis_pairs {
			return error('EXLR8 requires trellis ${item} is not served by this engine')
		}
	}
	for st in m.requires.stores {
		if st !in caps.stores {
			return error('EXLR8 requires store ${st} is not served by this engine')
		}
	}
	if m.requires.mixing !in caps.mixing {
		return error('EXLR8 requires mixing ${m.requires.mixing} is not served by this engine')
	}
}

// exlr8_manifest_validate_requires validates against the full engine profile.
pub fn exlr8_manifest_validate_requires(m &Exlr8Manifest) ! {
	if m.bundled_slices && !m.from_safetensors {
		return error('EXLR8 ${m.path}: bundled_slices requires a safetensors manifest')
	}
	if m.from_safetensors && m.format != exlr8_manifest_v4_format {
		return error('EXLR8 ${m.path}: safetensors manifest format ${m.format} is not ${exlr8_manifest_v4_format}')
	}
	exlr8_manifest_requires_validate(m, exlr8_engine_caps_full())!
}

// exlr8_manifest_parse_json parses a JSON manifest object.
pub fn exlr8_manifest_parse_json(text string, ctx string) !Exlr8Manifest {
	if text.trim_space().len == 0 {
		return error('EXLR8 ${ctx}: manifest JSON is empty')
	}
	raw := json2.decode[json2.Any](text) or {
		return error('EXLR8 ${ctx}: invalid manifest JSON: ${err}')
	}
	root := exlr8_json_obj(raw, '${ctx}: root')!
	format := exlr8_json_str(root['format'] or {
		return error('EXLR8 ${ctx}: missing required field format')
	}, '${ctx}.format')!
	exlr8_check_manifest_format(format) or {
		return error('EXLR8 ${ctx}: manifest format ${format} is not exlr8-v2-manifest or exlr8-v4-manifest')
	}
	layers_obj := exlr8_json_obj(root['layers'] or {
		return error('EXLR8 ${ctx}: missing required field layers')
	}, '${ctx}.layers')!
	mut layers := map[string]Exlr8LayerPlan{}
	for k, lv in layers_obj {
		exlr8_parse_layer_key(k)!
		layers[k] = exlr8_parse_layer_plan(lv, k)!
	}
	mut overrides := []string{}
	mut dense_layers := map[string]map[string]string{}
	if 'dense' in root {
		ov, dl := exlr8_parse_dense_field(root['dense'] or { return error('EXLR8 ${ctx}: missing dense') }, '${ctx}.dense')!
		overrides = ov.clone()
		dense_layers = dl.clone()
	}
	mut requires := Exlr8Requires{}
	if 'requires' in root {
		requires = exlr8_parse_requires(root['requires'] or { return error('EXLR8 ${ctx}: missing requires') }, '${ctx}.requires')!
	}
	if format == exlr8_manifest_v4_format && 'requires' !in root {
		return error('EXLR8 ${ctx}: a v4 manifest without requires')
	}
	return Exlr8Manifest{
		format:            format
		name:              exlr8_opt_str(root, 'name', ctx)!
		version:           exlr8_opt_str(root, 'version', ctx)!
		set_id:            exlr8_opt_str(root, 'set_id', ctx)!
		rule:              exlr8_opt_str(root, 'rule', ctx)!
		mtp_layer:         exlr8_opt_str(root, 'mtp_layer', ctx)!
		layers:            layers
		dense_overrides:   overrides
		dense_layers:      dense_layers
		requires:          requires
		from_safetensors:  false
		raw_manifest_json: text
	}
}

// ---- Manifest safetensors: qheal overlays and bundled TP index slices ----

fn exlr8_manifest_parse_lnn(tok string, ctx string) !int {
	if tok.len != 4 || tok[0] != u8(`L`) {
		return error('EXLR8 ${ctx}: expected Lnnn, got ${tok}')
	}
	mut v := 0
	for i in 1 .. 4 {
		c := tok[i]
		if c < u8(`0`) || c > u8(`9`) {
			return error('EXLR8 ${ctx}: expected Lnnn, got ${tok}')
		}
		v = v * 10 + int(c - u8(`0`))
	}
	return v
}

fn exlr8_manifest_parse_canonical_uint(s string, ctx string) !int {
	if s.len == 0 {
		return error('EXLR8 ${ctx}: empty integer')
	}
	if s.len > 1 && s[0] == u8(`0`) {
		return error('EXLR8 ${ctx}: leading zero in ${s}')
	}
	mut v := i64(0)
	for i in 0 .. s.len {
		c := s[i]
		if c < u8(`0`) || c > u8(`9`) {
			return error('EXLR8 ${ctx}: ${s} is not an integer')
		}
		d := i64(c - u8(`0`))
		if v > (i64(0x7fffffff) - d) / 10 {
			return error('EXLR8 ${ctx}: ${s} is out of range')
		}
		v = v * 10 + d
	}
	return int(v)
}

// exlr8_manifest_check_finite refuses NaN/Inf in qheal override tensors.
fn exlr8_manifest_check_finite(dtype string, raw []u8, ctx string) ! {
	match dtype {
		'F16' {
			if raw.len % 2 != 0 {
				return error('EXLR8 ${ctx}: F16 tensor byte length is odd')
			}
			for i in 0 .. raw.len / 2 {
				bits := u16(raw[i * 2]) | (u16(raw[i * 2 + 1]) << 8)
				if (bits & u16(0x7c00)) == u16(0x7c00) {
					return error('EXLR8 ${ctx}: non-finite F16 value')
				}
			}
		}
		'BF16' {
			if raw.len % 2 != 0 {
				return error('EXLR8 ${ctx}: BF16 tensor byte length is odd')
			}
			for i in 0 .. raw.len / 2 {
				bits := u16(raw[i * 2]) | (u16(raw[i * 2 + 1]) << 8)
				if (bits & u16(0x7f80)) == u16(0x7f80) {
					return error('EXLR8 ${ctx}: non-finite BF16 value')
				}
			}
		}
		'F32' {
			if raw.len % 4 != 0 {
				return error('EXLR8 ${ctx}: F32 tensor byte length is not a multiple of 4')
			}
			for i in 0 .. raw.len / 4 {
				bits := u32(raw[i * 4]) | (u32(raw[i * 4 + 1]) << 8)
					| (u32(raw[i * 4 + 2]) << 16) | (u32(raw[i * 4 + 3]) << 24)
				if (bits & u32(0x7f800000)) == u32(0x7f800000) {
					return error('EXLR8 ${ctx}: non-finite F32 value')
				}
			}
		}
		'F64' {
			if raw.len % 8 != 0 {
				return error('EXLR8 ${ctx}: F64 tensor byte length is not a multiple of 8')
			}
			for i in 0 .. raw.len / 8 {
				hi := raw[i * 8 + 7]
				mid := raw[i * 8 + 6]
				if (hi & 0x7f) == 0x7f && (mid & 0xf0) == 0xf0 {
					return error('EXLR8 ${ctx}: non-finite F64 value')
				}
			}
		}
		'F8_E4M3' {
			for i in 0 .. raw.len {
				if raw[i] == u8(0x7f) || raw[i] == u8(0xff) {
					return error('EXLR8 ${ctx}: non-finite F8_E4M3 value')
				}
			}
		}
		'F8_E8M0' {
			for i in 0 .. raw.len {
				if raw[i] == u8(0xff) {
					return error('EXLR8 ${ctx}: non-finite F8_E8M0 value')
				}
			}
		}
		'I8', 'U8', 'I16', 'U16', 'I32', 'U32', 'I64', 'U64' {}
		else {
			return error('EXLR8 ${ctx}: unsupported qheal dtype ${dtype}')
		}
	}
}

fn exlr8_manifest_qheal_dense_target(df &Exlr8DenseFile, stored string, full string) ! {
	if stored !in df.header.tensors {
		return error('EXLR8 ${full}: qheal tensor ${stored} is absent from ${df.path}')
	}
	if stored in df.vectors {
		return
	}
	for _, mtx in df.matrices {
		for suffix, tname in mtx.data {
			if tname == stored {
				if suffix in ['suh', 'svh', 's4', 's8', 'scale', 'e8m0'] {
					return
				}
				return error('EXLR8 ${full}: qheal override of discrete/record/checksum tensor ${stored} is refused')
			}
		}
	}
	return error('EXLR8 ${full}: qheal tensor ${stored} in ${df.path} is not an eligible vector or scale tensor')
}

fn exlr8_manifest_qheal_expert_target(idx &Exlr8ExpertIndex, stored string, full string) ! {
	if stored !in idx.header.tensors {
		return error('EXLR8 ${full}: qheal tensor ${stored} is absent from ${idx.path}')
	}
	mut rest := stored
	mut shared := false
	if rest.starts_with('shared.') {
		shared = true
		rest = rest[7..]
	}
	parts := rest.split('.')
	if parts.len != 3 {
		return error('EXLR8 ${full}: only expert side vectors are eligible, got ${stored}')
	}
	token := parts[0]
	if exlr8_is_native_store(token) {
		return error('EXLR8 ${full}: native store ${token} has no expert side vectors')
	}
	k4 := exlr8_name_width(token) or {
		return error('EXLR8 ${full}: only expert side vectors are eligible, got ${stored}')
	}
	if exlr8_width_name(k4) != token {
		return error('EXLR8 ${full}: non-canonical width token ${token}')
	}
	proj := parts[1]
	suffix := parts[2]
	eligible := ((proj == 'gate' || proj == 'up') && (suffix == 'su_block' || suffix == 'svh'))
		|| (proj == 'down' && (suffix == 'sv_block' || suffix == 'suh'))
	if !eligible {
		return error('EXLR8 ${full}: ${stored} is not an eligible expert side vector')
	}
	avail := if shared { idx.shared_widths } else { idx.widths }
	if token !in avail {
		return error('EXLR8 ${full}: expert side vector ${stored} is absent from layer ${idx.layer} widths')
	}
}

// exlr8_manifest_slices_meta_validate parses and validates the metadata
// `slices` JSON object ({"tpN/<store>/rankR": {...}}) and returns its keys.
fn exlr8_manifest_slices_meta_validate(meta map[string]string) !map[string]bool {
	mut out := map[string]bool{}
	if 'slices' !in meta {
		return out
	}
	raw := json2.decode[json2.Any](meta['slices']) or {
		return error('EXLR8 manifest slices metadata is not valid JSON: ${err}')
	}
	obj := exlr8_json_obj(raw, 'slices')!
	for key, vv in obj {
		parts := key.split('/')
		if parts.len != 3 {
			return error('EXLR8 slices metadata key ${key} must be tpN/<store>/rankR')
		}
		if !parts[0].starts_with('tp') || parts[0].len < 3 {
			return error('EXLR8 slices metadata key ${key} must start with tpN')
		}
		tp := exlr8_manifest_parse_canonical_uint(parts[0][2..], 'slices[${key}] tp')!
		if tp < 1 {
			return error('EXLR8 slices metadata key ${key} has tp ${tp} < 1')
		}
		store := parts[1]
		if !exlr8_is_native_store(store) {
			k4 := exlr8_name_width(store) or {
				return error('EXLR8 slices metadata key ${key}: invalid store ${store}')
			}
			if exlr8_width_name(k4) != store {
				return error('EXLR8 slices metadata key ${key}: non-canonical width ${store}')
			}
		}
		if !parts[2].starts_with('rank') || parts[2].len < 5 {
			return error('EXLR8 slices metadata key ${key} must end with rankR')
		}
		rank := exlr8_manifest_parse_canonical_uint(parts[2][4..], 'slices[${key}] rank')!
		if rank >= tp {
			return error('EXLR8 slices metadata key ${key}: rank ${rank} >= tp ${tp}')
		}
		vobj := exlr8_json_obj(vv, 'slices[${key}]')!
		if 'tp' in vobj {
			tv := exlr8_manifest_slice_meta_str(vobj['tp'] or { return error('EXLR8 slices[${key}].tp missing') }, '${key}.tp')!
			if tv != '${tp}' {
				return error('EXLR8 slices[${key}].tp ${tv} != ${tp}')
			}
		}
		if 'rank' in vobj {
			rv := exlr8_manifest_slice_meta_str(vobj['rank'] or { return error('EXLR8 slices[${key}].rank missing') }, '${key}.rank')!
			if rv != '${rank}' {
				return error('EXLR8 slices[${key}].rank ${rv} != ${rank}')
			}
		}
		if 'k' in vobj && !exlr8_is_native_store(store) {
			kv := exlr8_manifest_slice_meta_str(vobj['k'] or { return error('EXLR8 slices[${key}].k missing') }, '${key}.k')!
			parsed_k := exlr8_parse_width(kv) or {
				return error('EXLR8 slices[${key}].k ${kv} is not a width')
			}
			if exlr8_width_name(parsed_k) != store {
				return error('EXLR8 slices[${key}].k ${kv} != ${store}')
			}
		}
		if 'store' in vobj {
			sv := exlr8_manifest_slice_meta_str(vobj['store'] or { return error('EXLR8 slices[${key}].store missing') }, '${key}.store')!
			if sv != store {
				return error('EXLR8 slices[${key}].store ${sv} != ${store}')
			}
		}
		out[key] = true
	}
	return out
}

fn exlr8_manifest_slice_meta_str(v json2.Any, ctx string) !string {
	match v {
		string { return v }
		f64 {
			if math.is_nan(v) || math.is_inf(v, 0) || math.floor(v) != v {
				return error('EXLR8 ${ctx}: expected integer or string')
			}
			return i64(v).str()
		}
		f32 {
			return exlr8_manifest_slice_meta_str(f64(v), ctx)
		}
		i8, i16, int, i64, u8, u16, u32, u64 {
			return v.str()
		}
		else { return error('EXLR8 ${ctx}: expected integer or string') }
	}
}

fn exlr8_manifest_slice_parse(full string) !(int, string, int, string) {
	if !full.starts_with('slices.') {
		return error('EXLR8 ${full}: not a slices tensor')
	}
	rest := full[7..]
	tp_part := rest.all_before('.')
	after_tp := rest.all_after('.')
	store := after_tp.all_before('.')
	after_store := after_tp.all_after('.')
	rank_part := after_store.all_before('.')
	tname := after_store.all_after('.')
	if store.len == 0 || tname.len == 0 || !tp_part.starts_with('tp') || tp_part.len < 3
		|| !rank_part.starts_with('rank') || rank_part.len < 5 {
		return error('EXLR8 ${full}: invalid slices tensor name')
	}
	tp := exlr8_manifest_parse_canonical_uint(tp_part[2..], full)!
	if tp < 1 {
		return error('EXLR8 ${full}: tp ${tp} < 1')
	}
	if !exlr8_is_native_store(store) {
		k4 := exlr8_name_width(store) or {
			return error('EXLR8 ${full}: invalid store ${store}')
		}
		if exlr8_width_name(k4) != store {
			return error('EXLR8 ${full}: non-canonical width ${store}')
		}
	}
	rank := exlr8_manifest_parse_canonical_uint(rank_part[4..], full)!
	if rank >= tp {
		return error('EXLR8 ${full}: rank ${rank} >= tp ${tp}')
	}
	return tp, store, rank, tname
}

fn exlr8_manifest_validate_slice_tensor(root string, full string, tp int, store string, rank int, tname string, meta manifest.TensorMeta) ! {
	dot := tname.index('.') or {
		return error('EXLR8 ${full}: slice tensor ${tname} has no layer prefix')
	}
	layer := exlr8_manifest_parse_lnn(tname[..dot], full)!
	suffix := tname[dot + 1..]
	expected_dtype := match suffix {
		'chan', 'block' { 'F16' }
		'units' { 'I16' }
		'offset' { 'I64' }
		'checksum' { 'U64' }
		'signs' { 'I8' }
		'codebook' { 'U8' }
		else { return error('EXLR8 ${full}: invalid slice tensor suffix ${suffix}') }
	}
	if meta.dtype != expected_dtype {
		return error('EXLR8 ${full}: slice tensor ${tname} dtype ${meta.dtype}, expected ${expected_dtype}')
	}
	base := '${root}/index-slices/tp${tp}/${store}/rank${rank}.safetensors'
	if os.is_file(base) {
		bh := manifest.open_safetensors_header(base)!
		bt := bh.tensors[tname] or {
			return error('EXLR8 ${full}: slice tensor ${tname} absent from ${base}')
		}
		if bt.dtype != meta.dtype || !exlr8_dense_tensor_shape_eq(meta, bt.shape) {
			return error('EXLR8 ${full}: slice tensor ${tname} dtype/shape ${meta.dtype} ${meta.shape} != base ${bt.dtype} ${bt.shape}')
		}
		return
	}
	idxpath := '${root}/experts/exlr8-layer-${layer:03d}.index.safetensors'
	if !os.is_file(idxpath) {
		return error('EXLR8 ${full}: layer ${layer} index file is missing')
	}
	idx := exlr8_expert_index_load(idxpath)!
	is_store := exlr8_is_native_store(store)
	has_routed := if is_store { store in idx.stores } else { store in idx.widths }
	has_shared := if is_store { store in idx.shared_stores } else { store in idx.shared_widths }
	if !has_routed && !has_shared {
		return error('EXLR8 ${full}: layer ${layer} does not store ${store}')
	}
	if is_store && suffix in ['chan', 'block', 'signs', 'codebook'] {
		return error('EXLR8 ${full}: native slice ${store} has no ${suffix} tensor')
	}
	e_count := idx.n_routed_experts
	u := idx.units
	h := idx.hidden_size
	mut n := 0
	if has_routed {
		for e in 0 .. e_count {
			for unit in 0 .. u {
				if (u * e + unit + layer) % tp == rank {
					n++
				}
			}
		}
	}
	if has_shared {
		for unit in 0 .. u {
			if (u * e_count + unit + layer) % tp == rank {
				n++
			}
		}
	}
	nslots := (if has_routed { e_count } else { 0 }) + (if has_shared { 1 } else { 0 })
	expect := match suffix {
		'units' { [i64(n), i64(2)] }
		'offset', 'checksum' { [i64(n), i64(3)] }
		'chan' { [i64(n), i64(3), i64(128)] }
		'block' { [i64(nslots), i64(3), i64(h / 128)] }
		'signs' { [i64(2), i64(h)] }
		'codebook' { [i64(n)] }
		else { []i64{} }
	}
	if !exlr8_dense_tensor_shape_eq(meta, expect) {
		return error('EXLR8 ${full}: slice tensor ${tname} shape ${meta.shape}, expected ${expect}')
	}
}

// exlr8_manifest_validate_safetensors_overlays validates every qheal overlay
// and bundled TP index slice tensor in a packed manifest against the base
// release (FORMAT.md "Manifest safetensors").
fn exlr8_manifest_validate_safetensors_overlays(root string, header &manifest.SafetensorsFile, m &Exlr8Manifest) !map[string]Exlr8QhealTensor {
	mut qheal := map[string]Exlr8QhealTensor{}
	slice_meta_keys := exlr8_manifest_slices_meta_validate(header.metadata)!
	mut names := []string{cap: header.tensors.len}
	for k, _ in header.tensors {
		names << k
	}
	names.sort()
	mut needs_release := false
	for n in names {
		if !n.starts_with('slices.') && !n.starts_with('__pad.') {
			needs_release = true
		}
		if n.starts_with('slices.') {
			needs_release = true
		}
	}
	mut rel := Exlr8Release{}
	mut resolved := []string{}
	if needs_release {
		rel = exlr8_release_discover(root)!
		resolved = exlr8_release_resolve_dense(&rel, m.dense_overrides)!
	}
	mut dense_cache := map[string]Exlr8DenseFile{}
	mut idx_cache := map[int]Exlr8ExpertIndex{}
	mut seen_slice_keys := map[string]bool{}
	for full in names {
		if full.starts_with('__pad.') {
			return error('EXLR8 ${header.path}: packed safetensors manifest must not carry padding tensor ${full}')
		}
		meta := header.tensors[full]
		raw := exlr8_read_tensor_bytes(header, full)!
		exlr8_manifest_check_finite(meta.dtype, raw, '${header.path}: qheal ${full}')!
		if meta.dtype == 'U8' {
			if full.ends_with('.e8m0') {
				exlr8_manifest_check_finite('F8_E8M0', raw, '${header.path}: qheal ${full}')!
			} else if full.ends_with('.fp8') {
				exlr8_manifest_check_finite('F8_E4M3', raw, '${header.path}: qheal ${full}')!
			}
		}
		if full.starts_with('slices.') {
			tp, store, rank, tname := exlr8_manifest_slice_parse(full)!
			key := 'tp${tp}/${store}/rank${rank}'
			if key !in slice_meta_keys {
				return error('EXLR8 ${full}: slices metadata has no entry for ${key}')
			}
			seen_slice_keys[key] = true
			exlr8_manifest_validate_slice_tensor(root, full, tp, store, rank, tname, meta)!
			continue
		}
		mut kind := ''
		mut layer := -1
		mut ename := ''
		mut stored := ''
		if full.starts_with('dense.') {
			rest := full[6..]
			dot := rest.index('.') or {
				return error('EXLR8 ${full}: invalid manifest tensor namespace')
			}
			layer = exlr8_manifest_parse_lnn(rest[..dot], full)!
			stored = rest[dot + 1..]
			kind = 'dense'
		} else if full.starts_with('experts.') {
			rest := full[8..]
			dot := rest.index('.') or {
				return error('EXLR8 ${full}: invalid manifest tensor namespace')
			}
			layer = exlr8_manifest_parse_lnn(rest[..dot], full)!
			stored = rest[dot + 1..]
			kind = 'experts'
		} else if full.starts_with('vocab.') {
			stored = full[6..]
			kind = 'vocab'
		} else if full.starts_with('extra.') {
			rest := full[6..]
			dot := rest.index('.') or {
				return error('EXLR8 ${full}: invalid manifest tensor namespace')
			}
			ename = rest[..dot]
			stored = rest[dot + 1..]
			kind = 'extra'
		} else {
			return error('EXLR8 ${header.path}: invalid manifest tensor namespace ${full}')
		}
		if stored.len == 0 || (kind == 'extra' && ename.len == 0) {
			return error('EXLR8 ${full}: empty tensor name')
		}
		mut scope := ''
		match kind {
			'dense' {
				scope = 'dense.L${layer:03d}'
				fname := 'exlr8-dense-${layer:03d}.safetensors'
				mut found := ''
				for p in resolved {
					if os.file_name(p) == fname {
						found = p
						break
					}
				}
				if found.len == 0 {
					return error('EXLR8 ${full}: qheal tensor ${stored} is absent from resolved dense file ${fname}')
				}
				if found !in dense_cache {
					dense_cache[found] = exlr8_dense_file_load(found)!
				}
				df := dense_cache[found]
				exlr8_manifest_qheal_dense_target(&df, stored, full)!
				bm := df.header.tensors[stored]
				if bm.dtype != meta.dtype || !exlr8_dense_tensor_shape_eq(meta, bm.shape) {
					return error('EXLR8 ${full}: qheal dtype/shape ${meta.dtype} ${meta.shape} != base ${bm.dtype} ${bm.shape}')
				}
			}
			'vocab' {
				scope = 'vocab'
				fname := 'exlr8-vocab.safetensors'
				mut found := ''
				for p in resolved {
					if os.file_name(p) == fname {
						found = p
						break
					}
				}
				if found.len == 0 {
					return error('EXLR8 ${full}: qheal tensor ${stored} is absent from resolved ${fname}')
				}
				if found !in dense_cache {
					dense_cache[found] = exlr8_dense_file_load(found)!
				}
				df := dense_cache[found]
				exlr8_manifest_qheal_dense_target(&df, stored, full)!
				bm := df.header.tensors[stored]
				if bm.dtype != meta.dtype || !exlr8_dense_tensor_shape_eq(meta, bm.shape) {
					return error('EXLR8 ${full}: qheal dtype/shape ${meta.dtype} ${meta.shape} != base ${bm.dtype} ${bm.shape}')
				}
			}
			'extra' {
				scope = 'extra.${ename}'
				fname := 'exlr8-extra-${ename}.safetensors'
				mut found := ''
				for p in resolved {
					if os.file_name(p) == fname {
						found = p
						break
					}
				}
				if found.len == 0 {
					return error('EXLR8 ${full}: qheal tensor ${stored} is absent from resolved ${fname}')
				}
				if found !in dense_cache {
					dense_cache[found] = exlr8_dense_file_load(found)!
				}
				df := dense_cache[found]
				exlr8_manifest_qheal_dense_target(&df, stored, full)!
				bm := df.header.tensors[stored]
				if bm.dtype != meta.dtype || !exlr8_dense_tensor_shape_eq(meta, bm.shape) {
					return error('EXLR8 ${full}: qheal dtype/shape ${meta.dtype} ${meta.shape} != base ${bm.dtype} ${bm.shape}')
				}
			}
			else {
				scope = 'experts.L${layer:03d}'
				mut ipath := '${root}/experts/exlr8-layer-${layer:03d}.index.safetensors'
				if !os.is_file(ipath) {
					return error('EXLR8 ${full}: qheal tensor ${stored} is absent from layer ${layer} index')
				}
				if layer !in idx_cache {
					idx_cache[layer] = exlr8_expert_index_load(ipath)!
				}
				idx := idx_cache[layer]
				exlr8_manifest_qheal_expert_target(&idx, stored, full)!
				bm := idx.header.tensors[stored]
				if bm.dtype != meta.dtype || !exlr8_dense_tensor_shape_eq(meta, bm.shape) {
					return error('EXLR8 ${full}: qheal dtype/shape ${meta.dtype} ${meta.shape} != base ${bm.dtype} ${bm.shape}')
				}
			}
		}
		qheal[full] = Exlr8QhealTensor{
			full_name: full
			scope:     scope
			stored:    stored
			layer:     layer
			dtype:     meta.dtype
			shape:     meta.shape.clone()
			data:      raw
		}
	}
	for key, _ in slice_meta_keys {
		if key !in seen_slice_keys {
			return error('EXLR8 ${header.path}: slices metadata entry ${key} has no bundled tensors')
		}
	}
	return qheal
}

// exlr8_manifest_load_safetensors loads a packed manifest safetensors file
// (metadata format exlr8-v4-manifest, metadata manifest JSON), validates its
// qheal overlay tensors / bundled TP index slices against the base release,
// and runs the requires capability gate.
pub fn exlr8_manifest_load_safetensors(path string) !Exlr8Manifest {
	header := manifest.open_safetensors_header(path)!
	fmtv := header.metadata['format'] or { '' }
	if fmtv != exlr8_manifest_v4_format {
		return error('EXLR8 ${path}: manifest safetensors format ${fmtv} is not ${exlr8_manifest_v4_format}')
	}
	raw := header.metadata['manifest'] or { '' }
	if raw.len == 0 {
		return error('EXLR8 ${path}: safetensors manifest missing manifest metadata')
	}
	mut m := exlr8_manifest_parse_json(raw, path)!
	if m.format != exlr8_manifest_v4_format {
		return error('EXLR8 ${path}: embedded manifest format ${m.format} is not ${exlr8_manifest_v4_format}')
	}
	if 'name' in header.metadata {
		mname := header.metadata['name']
		if m.name.len == 0 {
			return error('EXLR8 ${path}: manifest safetensors metadata name ${mname} has no matching manifest.name')
		}
		if mname != m.name {
			return error('EXLR8 ${path}: manifest name ${mname} != ${m.name}')
		}
	}
	if 'set_id' in header.metadata && m.set_id.len > 0 && header.metadata['set_id'] != m.set_id {
		return error('EXLR8 ${path}: manifest set_id ${header.metadata['set_id']} != ${m.set_id}')
	}
	real := os.real_path(path)
	parent := os.dir(real)
	m.path = path
	m.root = if os.file_name(parent) == 'manifests' { os.dir(parent) } else { parent }
	m.from_safetensors = true
	m.bundled_slices = 'slices' in header.metadata
	if !m.bundled_slices {
		for tn, _ in header.tensors {
			if tn.starts_with('slices.') {
				m.bundled_slices = true
				break
			}
		}
	}
	m.qheal = exlr8_manifest_validate_safetensors_overlays(m.root, &header, &m)!
	exlr8_manifest_validate_requires(&m)!
	return m
}

fn exlr8_manifest_confine_path(real_root string, cand string) !string {
	real_cand := os.real_path(cand)
	prefix := if real_root.ends_with('/') { real_root } else { real_root + '/' }
	if !real_cand.starts_with(prefix) {
		return error('EXLR8 manifest path ${cand} escapes root ${real_root}')
	}
	return cand
}

// exlr8_manifest_find resolves a manifest by variant name or plain filename
// strictly confined under root: manifests/exlr8-manifest-NAME.json or
// .safetensors. Rejects path separators, traversal segments, and symlinks
// resolving outside root. A release shipping both extensions for the same NAME
// is refused.
pub fn exlr8_manifest_find(root string, name string) !string {
	if name.len == 0 {
		return error('EXLR8 manifest name is empty')
	}
	if name == '.' || name == '..' || name.contains('..') || name.contains('/')
		|| name.contains('\\') || name.contains('\0') {
		return error('EXLR8 manifest name ${name} contains disallowed path characters')
	}
	real_root := os.real_path(root)
	if name.ends_with('.json') || name.ends_with('.safetensors') {
		cand := os.join_path(root, 'manifests', name)
		if os.is_file(cand) {
			return exlr8_manifest_confine_path(real_root, cand)!
		}
		cand2 := os.join_path(root, name)
		if os.is_file(cand2) {
			return exlr8_manifest_confine_path(real_root, cand2)!
		}
		return error('EXLR8 manifest ${name} not found under ${root}')
	}
	mut matches := []string{}
	for ext in ['.safetensors', '.json'] {
		fname := 'exlr8-manifest-${name}${ext}'
		for base in [os.join_path(root, 'manifests'), root] {
			cand := os.join_path(base, fname)
			if os.is_file(cand) {
				matches << exlr8_manifest_confine_path(real_root, cand)!
				break
			}
		}
	}
	if matches.len > 1 {
		return error('EXLR8 ambiguous manifest ${name}: found both ${matches[0]} and ${matches[1]}')
	}
	if matches.len == 0 {
		return error('EXLR8 manifest ${name} not found under ${root}/manifests')
	}
	return matches[0]
}

// exlr8_manifest_load loads a manifest by path or variant name.
pub fn exlr8_manifest_load(root string, name string) !Exlr8Manifest {
	path := exlr8_manifest_find(root, name)!
	mut m := if path.ends_with('.safetensors') {
		exlr8_manifest_load_safetensors(path)!
	} else {
		text := os.read_file(path) or { return error('EXLR8 failed to read manifest ${path}: ${err}') }
		pm := exlr8_manifest_parse_json(text, path)!
		Exlr8Manifest{
			...pm
			path: path
			root: root
		}
	}
	if m.root.len == 0 {
		m.root = root
	}
	exlr8_manifest_validate_requires(&m)!
	return m
}

// exlr8_manifest_dense_widths returns the per-matrix dense width selection
// for layer L (and an empty map when this layer has none).
pub fn exlr8_manifest_dense_widths(m &Exlr8Manifest, layer int) map[string]string {
	key := layer.str()
	if key in m.dense_layers {
		return m.dense_layers[key].clone()
	}
	return map[string]string{}
}

// exlr8_manifest_layer returns layer L's width plan.
pub fn exlr8_manifest_layer(m &Exlr8Manifest, layer int) ?Exlr8LayerPlan {
	key := layer.str()
	if key in m.layers {
		return m.layers[key]
	}
	return none
}
