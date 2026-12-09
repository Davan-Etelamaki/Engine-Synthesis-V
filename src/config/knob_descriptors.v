module config



// KnobDescriptor is the single server-side source of truth for knob metadata:
// type, unit, static bounds, suggested step, hot (live-apply) vs boot-hard, and
// enum domains. Three consumers read this table and nothing else:
//   1. GET /admin/knobs embeds `knob_descriptors_json()` alongside the flat values
//      (additive: flat keys and their order are unchanged);
//   2. apply_knob_locked (runtime_config.v) validates against the same bounds, so a
//      400 can cite exactly the boundary the descriptor serves;
//   3. evidence audit rows store descriptor `type` verbatim (config_ns.value_type).
// Adding a knob means adding exactly one row here plus its apply arm; the console
// and CLI render new knobs typed without client-side tables.
pub struct KnobDescriptor {
pub mut:
	typ         string   // int | float | bool | enum | string | list_int
	unit        string   // '' when dimensionless
	min_v       f64      // meaningful for int/float/list_int (list_int: per element)
	max_v       f64      // meaningful for int/float/list_int
	step        f64      // UI increment hint; 0 = unset
	hot         bool     // false = boot-hard, requires restart
	max_ref     string   // non-empty => live max couples to this knob (see apply_knob_locked)
	write_only  bool     // true => POST-accepted but not returned by GET (secret); console renders a blank write-only input
	off_values  []string // non-empty for list_int: sentinel tokens that mean "off" (e.g. graph_buckets)
	enum_values []string // non-empty for typ == 'enum' (includes boolean domains)
}

// Internal marker separating the human-readable error message from structured
// violation fields carried inside V error strings (unit separator, never appears
// in messages). The /admin/knobs handler decodes this to build the machine-
// readable 400 envelope; CLI/console keep showing the clean message.
pub const violation_sep = '\x1f'

pub struct KnobViolation {
	pub param      string
	pub code       string // range | enum_values | parse
	pub constraint string // JSON fragment: {"min":64,"max":393216} / {"enum_values":[...]}
}

// tag_violation appends the structured violation payload to an error message.
pub fn tag_violation(msg string, param string, code string, constraint string) string {
	return '${msg}${violation_sep}${param}${violation_sep}${code}${violation_sep}${constraint}'
}

// split_violation separates a tagged error into its clean message and structured
// fields; untagged errors (invalid_json, unknown endpoints, ...) come back with
// had == false and the message unchanged.
pub fn split_violation(err string) (string, bool, KnobViolation) {
	if !err.contains(violation_sep) {
		return err, false, KnobViolation{}
	}
	parts := err.split(violation_sep)
	if parts.len != 4 {
		return err, false, KnobViolation{}
	}
	return parts[0], true, KnobViolation{
		param:      parts[1]
		code:       parts[2]
		constraint: parts[3]
	}
}

fn desc_int(min_v int, max_v int, hot bool) KnobDescriptor {
	return KnobDescriptor{ typ: 'int', unit: '', min_v: f64(min_v), max_v: f64(max_v), step: 1, hot: hot }
}

fn desc_int_unit(_name string, min_v int, max_v int, unit string, hot bool) KnobDescriptor {
	return KnobDescriptor{ typ: 'int', unit: unit, min_v: f64(min_v), max_v: f64(max_v), step: 1, hot: hot }
}

fn desc_bool() KnobDescriptor {
	return KnobDescriptor{
		typ:         'bool'
		unit:        ''
		step:        0
		hot:         true
		enum_values: ['true', 'false']
	}
}

// Boot-hard knobs are rejected by POST before range checks (restart-required),
// so their bounds are informational for rendering only.
fn desc_hard_str(unit string) KnobDescriptor {
	return KnobDescriptor{ typ: 'string', unit: unit, step: 0, hot: false }
}

fn desc_hard_i(unit string, min_v int, max_v int) KnobDescriptor {
	return KnobDescriptor{ typ: 'int', unit: unit, min_v: f64(min_v), max_v: f64(max_v), step: 1, hot: false }
}

// knob_descriptors returns the full descriptor table keyed by knob name. Keys and
// the apply_knob_locked arms must stay in lockstep; the admin_surface conformance
// leg asserts bidirectional completeness so drift fails the suite.
pub fn knob_descriptors() map[string]KnobDescriptor {
	mut d := map[string]KnobDescriptor{}
	// -- writable hot knobs (bounds identical to apply_knob_locked) --
	d['served_name'] = KnobDescriptor{ typ: 'string', hot: true }
	d['api_key'] = KnobDescriptor{ typ: 'string', hot: true, write_only: true }
	d['chunk_size'] = KnobDescriptor{ typ: 'int', unit: 'tokens', min_v: 64, max_v: 393216, step: 1, hot: true, max_ref: 'max_seq_len' }
	d['shared_chunk_size'] = KnobDescriptor{ typ: 'int', unit: 'tokens', min_v: 64, max_v: 393216, step: 1, hot: true, max_ref: 'chunk_size' }
	d['draft_tokens'] = desc_int_unit('draft_tokens', 0, 32, 'tokens', true)
	d['mtp_draft_tokens'] = desc_int_unit('mtp_draft_tokens', 0, 32, 'tokens', true)
	d['hybrid_tokens'] = desc_int_unit('hybrid_tokens', 1, 64, 'tokens', true)
	d['gs_mmap_enabled'] = desc_bool()
	d['gs_mtp_ride'] = desc_bool()
	d['gs_union'] = desc_bool()
	d['min_gs_draft_len'] = desc_int_unit('min_gs_draft_len', 1, 32, 'tokens', true)
	d['replay_max_tokens'] = desc_int_unit('replay_max_tokens', 1, 4096, 'tokens', true)
	d['replay_gate_rounds'] = desc_int(0, 16, true)
	d['replay_relax_veto'] = desc_bool()
	d['replay_skip_mtp'] = desc_bool()
	d['replay_batch_cap'] = desc_bool()
	d['dev_extents'] = desc_bool()
	d['replay_ramp_cap'] = desc_bool()
	d['sealkv_enabled'] = desc_bool()
	d['sealkv_tail_pages'] = desc_int_unit('sealkv_tail_pages', 1, 16, 'pages', true)
	d['xpool_reclaim'] = desc_bool()
	d['cow_snapshots'] = desc_bool()
	d['gdn_staged'] = desc_bool()
	d['dual_stream_dma'] = desc_bool()
	d['ple_markov_pref'] = desc_bool()
	d['moe_conf_topk'] = desc_bool()
	d['moe_conf_thresh'] = KnobDescriptor{ typ: 'float', unit: 'probability', min_v: 0.0, max_v: 1.0, step: 0.01, hot: true }
	d['nvfp4_online'] = desc_bool()
	d['nvfp4_fast_q'] = desc_bool()
	d['nvfp4_fast_dq'] = desc_bool()
	d['loop_passes'] = desc_int_unit('loop_passes', 1, 4, 'passes', true)
	d['graph_buckets'] = KnobDescriptor{
		typ:        'list_int'
		unit:       'batch widths'
		min_v:      1
		max_v:      8192
		step:       0
		hot:        true
		off_values: ['', '0', 'off', 'false', 'no'] // whole-value sentinels: empty bucket set == CUDA graphs off
	}
	d['disk_tier_limit_gb'] = desc_int_unit('disk_tier_limit_gb', 0, 16384, 'GiB', true)
	d['disk_cache_mb'] = desc_int_unit('disk_cache_mb', 0, 16777216, 'MiB', true) // 16384 GiB expressed in MiB
	// -- boot-hard knobs (hot: false; POST answers restart-required 400) --
	d['port'] = desc_hard_i('', 1, 65535)
	d['model_dir'] = desc_hard_str('')
	d['max_batch_size'] = desc_hard_i('rows', 1, 256)
	d['max_seq_len'] = desc_hard_i('tokens', 64, 393216)
	d['contexts'] = desc_hard_i('lanes', 1, 256)
	d['page_size'] = desc_hard_i('tokens', 1, 4096)
	d['ple_hot_rows'] = desc_hard_i('rows', 0, 1048576)
	d['sysmem_kv_mb'] = desc_hard_i('MiB', 0, 2097152)
	d['gs_mmap_path'] = desc_hard_str('')
	d['disk_tier_path'] = desc_hard_str('')
	return d
}

// knob_names_sorted returns every knob name in deterministic order; backs the
// unknown-knob 400 ("valid knobs: ...") so that message also derives from this
// single source.
pub fn knob_names_sorted() []string {
	mut names := []string{cap: knob_descriptors().len}
	for name, _ in knob_descriptors() {
		names << name
	}
	names.sort()
	return names
}

// admin_snapshot_meta_names lists GET /admin/knobs keys that are transport meta
// rather than knobs; the completeness conformance leg excludes exactly these.
pub const admin_snapshot_meta_names = ['epoch', 'graph_buckets_empty']

fn fmt_num(v f64) string {
	if v == f64(int(v)) {
		return '${int(v)}'
	}
	return '${v}'
}

// knob_descriptors_json serializes the table deterministically: keys sorted,
// fields in fixed order, null-free optionals (unit omitted when empty,
// min/max/step only for numeric types, max_ref/off_values/enum_values/write_only only when set).
pub fn knob_descriptors_json() string {
	desc := knob_descriptors()
	mut names := []string{cap: desc.len}
	for name, _ in desc {
		names << name
	}
	names.sort()
	mut out := '{'
	for i, name in names {
		d := desc[name]!
		if i > 0 {
			out += ','
		}
		out += '${jstr(name)}:{"type":${jstr(d.typ)},'
		if d.unit.len > 0 {
			out += '"unit":${jstr(d.unit)},'
		}
		if d.typ == 'int' || d.typ == 'float' || d.typ == 'list_int' {
			out += '"min":${fmt_num(d.min_v)},"max":${fmt_num(d.max_v)},'
			if d.step > 0 {
				out += '"step":${fmt_num(d.step)},'
			}
		}
		out += '"hot":${if d.hot { 'true' } else { 'false' }}'
		if d.write_only {
			out += ',"write_only":true'
		}
		if d.max_ref.len > 0 {
			out += ',"max_ref":${jstr(d.max_ref)}'
		}
		if d.off_values.len > 0 {
			out += ',"off_values":${str_arr_json(d.off_values)}'
		}
		if d.enum_values.len > 0 {
			out += ',"enum_values":${str_arr_json(d.enum_values)}'
		}
		out += '}'
	}
	out += '}'
	return out
}

// jstr JSON-encodes a string. Knob names/values are ASCII printable; the
// escapes below cover everything that can realistically appear.
fn jstr(s string) string {
	mut out := s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
	out = out.replace('\x00', '')
	return '"${out}"'
}

fn str_arr_json(vals []string) string {
	mut out := '['
	for i, v in vals {
		if i > 0 {
			out += ','
		}
		out += jstr(v)
	}
	out += ']'
	return out
}
