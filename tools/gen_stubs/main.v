// Pure-V deterministic C link-stub generator and header-parity verifier.
// Reads split headers under kernels/include/es_kernels/*.h and detail/*.h, extracts every
// exported es_* C function prototype, and either emits deterministic C11 link
// stubs with a GEN-GOV-01 SHA-256 provenance manifest or verifies exact symbol,
// return-type, parameter-type, orphan, and intra-group duplicate parity.
module main

import crypto.sha256
import os

const gen_stubs_version = '1.1.0'
const gen_stubs_source = 'tools/gen_stubs/main.v'

const c_type_names = [
	'void',
	'char',
	'short',
	'int',
	'long',
	'float',
	'double',
	'signed',
	'unsigned',
	'const',
	'volatile',
	'restrict',
	'struct',
	'enum',
	'bool',
	'_Bool',
	'int8_t',
	'uint8_t',
	'int16_t',
	'uint16_t',
	'int32_t',
	'uint32_t',
	'int64_t',
	'uint64_t',
	'size_t',
	'ssize_t',
	'ptrdiff_t',
	'uintptr_t',
	'intptr_t',
	'es_stream_t',
	'es_event_t',
	'es_graph_t',
	'es_graph_node_t',
	'es_graph_switch_handle_t',
	'es_status_t',
	'es_verify_packet_t',
	'es_graph_registry_profile_t',
	'es_kv_sku_tuning_plan_t',
	'EsGraphDesc',
]

enum RunMode {
	emit
	check_parity
}

struct CliConfig {
	mode          RunMode
	headers_dir   string
	out_dir       string
	stubs_dir     string
	manifest_path string
}

struct CParam {
	raw_decl  string
	norm_type string
	name      string
}

struct CFnProto {
	header_name string
	ret_type    string
	name        string
	params      []CParam
	raw_params  string
}

struct FnPrefix {
	ret_type string
	name     string
}

struct StubDef {
	file_path   string
	link_group  string
	ret_type    string
	name        string
	param_types []string
}

fn sha256_hex(data string) string {
	digest := sha256.sum(data.bytes())
	hex_chars := '0123456789abcdef'
	mut out := []u8{len: digest.len * 2}
	for i, b in digest {
		out[i * 2] = hex_chars[int(b >> 4)]
		out[i * 2 + 1] = hex_chars[int(b & 0x0f)]
	}
	return out.bytestr()
}

fn normalize_rel_path(raw string) string {
	slash := raw.replace('\\', '/')
	mut parts := []string{}
	for seg in slash.split('/') {
		if seg.len == 0 || seg == '.' {
			continue
		}
		parts << seg
	}
	if parts.len == 0 {
		return '.'
	}
	mut norm := parts.join('/')
	if slash.starts_with('/') {
		norm = '/${norm}'
	}
	return norm
}

fn write_file_atomic(path string, data string) ! {
	tmp_path := '${path}.tmp.${os.getpid()}'
	os.write_file(tmp_path, data) or {
		wmsg := err.msg()
		if os.exists(tmp_path) {
			os.rm(tmp_path) or {
				return error('cannot write ${path}: ${wmsg}; cleanup ${tmp_path} failed: ${err.msg()}')
			}
		}
		return error('cannot write ${tmp_path}: ${wmsg}')
	}
	os.mv(tmp_path, path) or {
		mmsg := err.msg()
		if os.exists(tmp_path) {
			os.rm(tmp_path) or {
				return error('cannot rename ${tmp_path} -> ${path}: ${mmsg}; cleanup failed: ${err.msg()}')
			}
		}
		return error('cannot rename ${tmp_path} -> ${path}: ${mmsg}')
	}
}

fn strip_c_comments(src string) string {
	mut out := []u8{cap: src.len}
	mut i := 0
	for i < src.len {
		ch := src[i]
		if ch == `/` && i + 1 < src.len && src[i + 1] == `*` {
			i += 2
			for i + 1 < src.len && !(src[i] == `*` && src[i + 1] == `/`) {
				if src[i] == `\n` {
					out << `\n`
				}
				i++
			}
			i += 2
			continue
		}
		if ch == `/` && i + 1 < src.len && src[i + 1] == `/` {
			for i < src.len && src[i] != `\n` {
				i++
			}
			continue
		}
		out << ch
		i++
	}
	return out.bytestr()
}

fn collapse_ws(s string) string {
	mut out := []u8{cap: s.len}
	mut prev_ws := true
	for i := 0; i < s.len; i++ {
		ch := s[i]
		if ch == ` ` || ch == `\t` || ch == `\r` || ch == `\n` {
			if !prev_ws {
				out << ` `
				prev_ws = true
			}
			continue
		}
		out << ch
		prev_ws = false
	}
	if out.len > 0 && out[out.len - 1] == ` ` {
		out.delete_last()
	}
	return out.bytestr()
}

fn is_ident_byte(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `_`
}

fn normalize_c_type(raw string) string {
	s := collapse_ws(raw)
	if s.len == 0 {
		return ''
	}
	mut out := []u8{cap: s.len}
	mut i := 0
	for i < s.len {
		ch := s[i]
		if ch == `*` {
			// Drop any space immediately before '*'.
			if out.len > 0 && out[out.len - 1] == ` ` {
				out.delete_last()
			}
			out << `*`
			i++
			// Skip whitespace after '*'; re-insert a single space only before an ident token.
			for i < s.len && s[i] == ` ` {
				i++
			}
			if i < s.len && is_ident_byte(s[i]) {
				out << ` `
			}
			continue
		}
		if ch == `[` {
			if out.len > 0 && out[out.len - 1] == ` ` {
				out.delete_last()
			}
			out << `[`
			i++
			continue
		}
		out << ch
		i++
	}
	return out.bytestr().trim_space()
}

fn extract_param_name(param string) string {
	p := collapse_ws(param)
	if p.len == 0 || p == 'void' {
		return ''
	}
	mut end := p.len
	// Trim trailing array suffix if present (e.g., x[8]).
	if end > 0 && p[end - 1] == `]` {
		for end > 0 && p[end - 1] != `[` {
			end--
		}
		if end > 0 {
			end--
		}
	}
	for end > 0 && (p[end - 1] == ` ` || p[end - 1] == `\t`) {
		end--
	}
	if end == 0 || !is_ident_byte(p[end - 1]) {
		return ''
	}
	mut start := end
	for start > 0 && is_ident_byte(p[start - 1]) {
		start--
	}
	if start == 0 {
		return ''
	}
	ident := p[start..end]
	prefix := p[..start].trim_space()
	if prefix.len == 0 || ident in c_type_names {
		return ''
	}
	return ident
}

fn normalize_param_type(raw_decl string) string {
	p := collapse_ws(raw_decl)
	if p.len == 0 || p == 'void' {
		return ''
	}
	mut tail := ''
	mut head := p
	if head[head.len - 1] == `]` {
		bracket := head.index('[') or { -1 }
		if bracket >= 0 {
			tail = collapse_ws(head[bracket..])
			head = head[..bracket].trim_space()
		}
	}
	if head.len == 0 {
		return tail
	}
	if !is_ident_byte(head[head.len - 1]) {
		return normalize_c_type(head) + tail
	}
	mut start := head.len
	for start > 0 && is_ident_byte(head[start - 1]) {
		start--
	}
	if start == 0 {
		return normalize_c_type(head) + tail
	}
	ident := head[start..]
	prefix := head[..start].trim_space()
	if prefix.len == 0 || ident in c_type_names {
		return normalize_c_type(head) + tail
	}
	return normalize_c_type(prefix) + tail
}

fn parse_params(raw_params string) []CParam {
	cleaned := collapse_ws(raw_params)
	if cleaned.len == 0 || cleaned == 'void' {
		return []CParam{}
	}
	mut params := []CParam{}
	for part in cleaned.split(',') {
		p := part.trim_space()
		if p.len == 0 || p == 'void' {
			continue
		}
		params << CParam{
			raw_decl:  p
			norm_type: normalize_param_type(p)
			name:      extract_param_name(p)
		}
	}
	return params
}

fn param_types_of(params []CParam) []string {
	mut out := []string{cap: params.len}
	for p in params {
		out << p.norm_type
	}
	return out
}

fn parse_fn_header_prefix(prefix string) ?FnPrefix {
	mut s := collapse_ws(prefix)
	if s.starts_with('extern "C" ') {
		s = s['extern "C" '.len..].trim_space()
	}
	if s.starts_with('static ') || s.starts_with('inline ') || s.starts_with('typedef ') {
		return none
	}
	mut name_end := s.len
	for name_end > 0 && s[name_end - 1] == ` ` {
		name_end--
	}
	mut name_start := name_end
	for name_start > 0 && is_ident_byte(s[name_start - 1]) {
		name_start--
	}
	if name_start == name_end {
		return none
	}
	fn_name := s[name_start..name_end]
	if !fn_name.starts_with('es_') {
		return none
	}
	ret := normalize_c_type(s[..name_start])
	if ret.len == 0 {
		return none
	}
	if ret.contains('return') || ret.contains('=') {
		return none
	}
	return FnPrefix{
		ret_type: ret
		name:     fn_name
	}
}

fn parse_header_protos(header_name string, raw_src string) []CFnProto {
	clean := strip_c_comments(raw_src)
	lines := clean.split('\n')
	mut protos := []CFnProto{}
	mut stmt := ''
	mut paren_depth := 0
	for raw_line in lines {
		line := raw_line.trim_space()
		if line.len == 0 {
			continue
		}
		if paren_depth == 0 && (line.starts_with('#') || line.starts_with('typedef ')
			|| line.starts_with('struct ') || line.starts_with('enum ') || line.starts_with('}')) {
			stmt = ''
			continue
		}
		if line.starts_with('extern "C"') {
			continue
		}
		if stmt.len == 0 {
			stmt = line
		} else {
			stmt = '${stmt} ${line}'
		}
		for i := 0; i < line.len; i++ {
			if line[i] == `(` {
				paren_depth++
			} else if line[i] == `)` {
				paren_depth--
			}
		}
		if paren_depth <= 0 && stmt.ends_with(';') {
			open_idx := stmt.index('(') or {
				stmt = ''
				paren_depth = 0
				continue
			}
			close_idx := stmt.last_index(')') or {
				stmt = ''
				paren_depth = 0
				continue
			}
			if close_idx > open_idx {
				prefix := stmt[..open_idx]
				raw_params := stmt[open_idx + 1..close_idx]
				if fp := parse_fn_header_prefix(prefix) {
					protos << CFnProto{
						header_name: header_name
						ret_type:    fp.ret_type
						name:        fp.name
						params:      parse_params(raw_params)
						raw_params:  collapse_ws(raw_params)
					}
				}
			}
			stmt = ''
			paren_depth = 0
		} else if paren_depth < 0 {
			stmt = ''
			paren_depth = 0
		}
	}
	return protos
}

fn collect_c_files_recursive(dir string) ![]string {
	mut out := []string{}
	entries := os.ls(dir) or { return error('cannot list ${dir}: ${err.msg()}') }
	for entry in entries {
		full := os.join_path(dir, entry)
		// Never follow directory or file symlinks (prevents cycles and root escapes).
		if os.is_link(full) {
			continue
		}
		if os.is_dir(full) {
			sub := collect_c_files_recursive(full)!
			out << sub
		} else if entry.ends_with('.c') {
			out << full
		}
	}
	out.sort()
	return out
}

fn parse_link_file_defs(file_path string, raw_src string) []StubDef {
	clean := strip_c_comments(raw_src)
	lines := clean.split('\n')
	link_group := normalize_rel_path(os.dir(file_path))
	mut defs := []StubDef{}
	mut stmt := ''
	mut paren_depth := 0
	mut brace_depth := 0
	for raw_line in lines {
		line := raw_line.trim_space()
		if line.len == 0 {
			continue
		}
		if brace_depth == 0 && paren_depth == 0 && line.starts_with('#') {
			continue
		}
		if brace_depth == 0 {
			if stmt.len == 0 {
				stmt = line
			} else {
				stmt = '${stmt} ${line}'
			}
			for i := 0; i < line.len; i++ {
				ch := line[i]
				if ch == `(` {
					paren_depth++
				} else if ch == `)` {
					paren_depth--
				} else if ch == `{` {
					brace_depth++
					break
				}
			}
			if brace_depth > 0 {
				sig_end := stmt.index('{') or { stmt.len }
				sig := stmt[..sig_end]
				open_idx := sig.index('(') or {
					stmt = ''
					paren_depth = 0
					continue
				}
				close_idx := sig.last_index(')') or {
					stmt = ''
					paren_depth = 0
					continue
				}
				if close_idx > open_idx {
					prefix := sig[..open_idx]
					raw_params := sig[open_idx + 1..close_idx]
					if fp := parse_fn_header_prefix(prefix) {
						defs << StubDef{
							file_path:   normalize_rel_path(file_path)
							link_group:  link_group
							ret_type:    fp.ret_type
							name:        fp.name
							param_types: param_types_of(parse_params(raw_params))
						}
					}
				}
				stmt = ''
				paren_depth = 0
				mut first_open := true
				for i := 0; i < line.len; i++ {
					if line[i] == `{` {
						if first_open {
							first_open = false
						} else {
							brace_depth++
						}
					} else if line[i] == `}` {
						brace_depth--
					}
				}
			} else if paren_depth <= 0 && stmt.ends_with(';') {
				stmt = ''
				paren_depth = 0
			}
		} else {
			for i := 0; i < line.len; i++ {
				if line[i] == `{` {
					brace_depth++
				} else if line[i] == `}` {
					brace_depth--
				}
			}
		}
	}
	return defs
}

fn return_expr_for_type(ret_type string) !string {
	t := normalize_c_type(ret_type)
	return match t {
		'void' { '' }
		'es_status_t', 'int', 'int32_t' { 'ES_ERR_UNSUPPORTED' }
		'size_t', 'uint32_t', 'uint64_t', 'int64_t' { '0' }
		'float' { '0.0f' }
		'double' { '0.0' }
		else {
			if t.ends_with('*') {
				'NULL'
			} else {
				return error('unsupported non-pointer return type "${t}" for stub generation')
			}
		}
	}
}

fn render_link_c_unit(header_name string, protos []CFnProto) !string {
	mut sb := []string{}
	sb << '/* AUTO-GENERATED by ${gen_stubs_source} v${gen_stubs_version} — do not edit manually. */'
	sb << '#include "es_kernels/${header_name}"'
	sb << ''
	for p in protos {
		param_str := if p.params.len == 0 { 'void' } else { p.raw_params }
		sb << '${p.ret_type} ${p.name}(${param_str}) {'
		for prm in p.params {
			if prm.name.len > 0 {
				sb << '    (void)${prm.name};'
			}
		}
		ret_expr := return_expr_for_type(p.ret_type)!
		if ret_expr.len == 0 {
			sb << '    return;'
		} else {
			sb << '    return ${ret_expr};'
		}
		sb << '}'
		sb << ''
	}
	return sb.join('\n')
}

fn load_all_protos(headers_dir string) !([]CFnProto, map[string][]CFnProto, map[string]string) {
	entries := os.ls(headers_dir) or { return error('cannot list ${headers_dir}: ${err.msg()}') }
	mut header_files := []string{}
	for e in entries {
		full := os.join_path(headers_dir, e)
		if os.is_link(full) {
			continue
		}
		if e.ends_with('.h') && e != 'types.h' && os.is_file(full) {
			header_files << e
		}
	}
	detail_dir := os.join_path(headers_dir, 'detail')
	if os.is_dir(detail_dir) && !os.is_link(detail_dir) {
		detail_entries := os.ls(detail_dir) or {
			return error('cannot list ${detail_dir}: ${err.msg()}')
		}
		for e in detail_entries {
			full := os.join_path(detail_dir, e)
			if os.is_link(full) {
				continue
			}
			if e.ends_with('.h') && e != 'types.h' && os.is_file(full) {
				header_files << 'detail/${e}'
			}
		}
	}
	header_files.sort()
	if header_files.len == 0 {
		return error('zero non-types.h headers found in ${headers_dir} (or detail/)')
	}
	mut all := []CFnProto{}
	mut by_header := map[string][]CFnProto{}
	mut hashes := map[string]string{}
	for hname in header_files {
		full := os.join_path(headers_dir, hname)
		raw := os.read_file(full) or { return error('cannot read ${full}: ${err.msg()}') }
		hashes[hname] = sha256_hex(raw)
		ps := parse_header_protos(hname, raw)
		by_header[hname] = ps
		all << ps
	}
	return all, by_header, hashes
}

fn run_emit(cfg CliConfig) ! {
	_, by_header, in_hashes := load_all_protos(cfg.headers_dir)!
	out_dir_norm := normalize_rel_path(cfg.out_dir)
	os.mkdir_all(out_dir_norm) or {
		return error('cannot create out dir ${out_dir_norm}: ${err.msg()}')
	}
	mut hnames := by_header.keys()
	hnames.sort()
	mut manifest := []string{}
	manifest << 'path | owner | generator_src | generator_version | input_hash | output_hash'
	for hname in hnames {
		ps := by_header[hname] or { []CFnProto{} }
		if ps.len == 0 {
			continue
		}
		stem := hname.all_before_last('.').replace('/', '_')
		out_name := 'es_gen_${stem}.c'
		out_path := normalize_rel_path(os.join_path(out_dir_norm, out_name))
		body := render_link_c_unit(hname, ps)!
		write_file_atomic(out_path, body)!
		in_hash := in_hashes[hname] or { '' }
		out_hash := sha256_hex(body)
		manifest << '${out_path} | Kernel-HAL-Lead | ${gen_stubs_source} | ${gen_stubs_version} | ${in_hash} | ${out_hash}'
	}
	if cfg.manifest_path.len > 0 {
		manifest_norm := normalize_rel_path(cfg.manifest_path)
		parent := os.dir(manifest_norm)
		if parent.len > 0 && parent != '.' {
			os.mkdir_all(parent) or {
				return error('cannot create manifest dir ${parent}: ${err.msg()}')
			}
		}
		write_file_atomic(manifest_norm, manifest.join('\n') + '\n')!
	}
	println('gen_stubs: emitted ${manifest.len - 1} files to ${out_dir_norm}')
}

fn run_check_parity(cfg CliConfig) ! {
	protos, _, _ := load_all_protos(cfg.headers_dir)!
	c_files := collect_c_files_recursive(cfg.stubs_dir)!
	if c_files.len == 0 {
		return error('zero .c files found in ${cfg.stubs_dir}')
	}
	mut proto_map := map[string]CFnProto{}
	for p in protos {
		if p.name !in proto_map {
			proto_map[p.name] = p
		}
	}
	mut def_map := map[string][]StubDef{}
	mut group_seen := map[string]string{}
	mut duplicates := 0
	mut orphans := 0
	for cf in c_files {
		raw := os.read_file(cf) or { return error('cannot read ${cf}: ${err.msg()}') }
		for d in parse_link_file_defs(cf, raw) {
			gkey := '${d.link_group}|${d.name}'
			if gkey in group_seen {
				prev_file := group_seen[gkey]
				eprintln('DUPLICATE: ${d.name} in group ${d.link_group} (${prev_file} and ${d.file_path})')
				duplicates++
			} else {
				group_seen[gkey] = d.file_path
			}
			if d.name !in proto_map {
				eprintln('ORPHAN: ${d.file_path}: ${d.name} not declared in ${cfg.headers_dir}')
				orphans++
			}
			def_map[d.name] << d
		}
	}
	mut missing := 0
	mut mismatched := 0
	mut proto_names := proto_map.keys()
	proto_names.sort()
	for name in proto_names {
		p := proto_map[name]
		if name !in def_map {
			eprintln('MISSING: ${p.header_name}: ${p.ret_type} ${p.name}(${p.params.len} params)')
			missing++
			continue
		}
		defs := def_map[name]
		hdr_ptypes := param_types_of(p.params)
		for d in defs {
			if d.ret_type != p.ret_type {
				eprintln('MISMATCH: ${p.name} return header=${p.ret_type} impl=${d.file_path}:${d.ret_type}')
				mismatched++
				continue
			}
			if d.param_types.len != hdr_ptypes.len {
				eprintln('MISMATCH: ${p.name} argc header=${hdr_ptypes.len} impl=${d.file_path}:${d.param_types.len}')
				mismatched++
				continue
			}
			for idx, ht in hdr_ptypes {
				st := d.param_types[idx]
				if st != ht {
					eprintln('MISMATCH: ${p.name} arg #${idx} header=${ht} impl=${d.file_path}:${st}')
					mismatched++
				}
			}
		}
	}
	if missing > 0 || mismatched > 0 || orphans > 0 || duplicates > 0 {
		return error('parity failed: missing=${missing} mismatched=${mismatched} orphan=${orphans} duplicate=${duplicates} total_protos=${proto_names.len}')
	}
	println('gen_stubs: PASS parity verified (${proto_names.len} symbols across ${c_files.len} files)')
}

fn parse_cli(args []string) !CliConfig {
	mut mode := RunMode.check_parity
	mut headers_dir := 'kernels/include/es_kernels'
	mut out_dir := 'kernels/cuda/stubs/generated'
	mut stubs_dir := 'kernels/cuda/stubs'
	mut manifest_path := ''
	mut i := 1
	for i < args.len {
		arg := args[i]
		if arg == '--emit' {
			mode = .emit
			i++
		} else if arg == '--check-parity' {
			mode = .check_parity
			i++
		} else if arg.starts_with('--headers-dir=') {
			val := arg['--headers-dir='.len..].trim_space()
			if val.len == 0 {
				return error('--headers-dir requires a non-empty path')
			}
			headers_dir = val
			i++
		} else if arg.starts_with('--out-dir=') {
			val := arg['--out-dir='.len..].trim_space()
			if val.len == 0 {
				return error('--out-dir requires a non-empty path')
			}
			out_dir = val
			i++
		} else if arg.starts_with('--stubs-dir=') {
			val := arg['--stubs-dir='.len..].trim_space()
			if val.len == 0 {
				return error('--stubs-dir requires a non-empty path')
			}
			stubs_dir = val
			i++
		} else if arg.starts_with('--manifest=') {
			val := arg['--manifest='.len..].trim_space()
			if val.len == 0 {
				return error('--manifest requires a non-empty path')
			}
			manifest_path = val
			i++
		} else if arg == '--help' || arg == '-h' {
			println('usage: gen_stubs [--emit|--check-parity] [--headers-dir=DIR] [--out-dir=DIR] [--stubs-dir=DIR] [--manifest=FILE]')
			exit(0)
		} else {
			return error('unknown argument: ${arg}')
		}
	}
	return CliConfig{
		mode:          mode
		headers_dir:   headers_dir
		out_dir:       out_dir
		stubs_dir:     stubs_dir
		manifest_path: manifest_path
	}
}

fn main() {
	cfg := parse_cli(os.args) or {
		eprintln('ERROR: ${err.msg()}')
		exit(2)
	}
	match cfg.mode {
		.emit {
			run_emit(cfg) or {
				eprintln('ERROR: ${err.msg()}')
				exit(1)
			}
		}
		.check_parity {
			run_check_parity(cfg) or {
				eprintln('ERROR: ${err.msg()}')
				exit(1)
			}
		}
	}
}
