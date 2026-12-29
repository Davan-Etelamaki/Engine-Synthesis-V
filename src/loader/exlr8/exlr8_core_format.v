module exlr8

import math

// EXLR8 core format vocabulary (FORMAT.md): format/scheme metadata, codebook
// names and validation, exact width names (quarter-bit units), dense format
// strings, sides and solves. Pure validation; no file I/O.

pub const exlr8_format_v2 = 'exlr8-v2'
pub const exlr8_format_v4 = 'exlr8-v4'
pub const exlr8_manifest_format_v2 = 'exlr8-v2-manifest'
pub const exlr8_manifest_format_v4 = 'exlr8-v4-manifest'
pub const exlr8_scheme_trellis_v4 = 'exlr8-trellis-v4'
pub const exlr8_scheme_native_v4 = 'exlr8-native-v4'
pub const exlr8_native_mxfp4 = 'mxfp4'
pub const exlr8_native_fp8b32 = 'fp8b32'

// Exlr8Side is the sharded side of a dense matrix (record field 4).
pub enum Exlr8Side {
	replicated
	output
	input
}

pub enum Exlr8Solve {
	rtn
	hessian
}

// Exlr8DenseKind is the internal kind number used by the reference loader.
// int8_g has no legacy record code (its format string requires `matrices`).
pub enum Exlr8DenseKind {
	trellis = 1
	int4_g32 = 2
	mxfp8 = 3
	fp8_b128 = 4
	fp8_row = 5
	bf16 = 6
	fp32 = 7
	fp8_b32 = 8
	row_trellis = 9
	int8_g = 10
}

pub struct Exlr8DenseFormat {
pub:
	kind      Exlr8DenseKind
	width_k4  int // trellis/row-trellis: K in quarter units
	group     int // int8 gG: G (16/32/64/128)
	text      string
}

pub fn exlr8_is_format_name(fmt string) bool {
	return fmt == exlr8_format_v2 || fmt == exlr8_format_v4
}

pub fn exlr8_format_from_metadata(metadata map[string]string) !string {
	fmt := metadata['format'] or { return error('EXLR8: safetensors metadata has no format') }
	if !exlr8_is_exlr8_metadata(metadata) {
		return error('EXLR8: unsupported format ${fmt} (expected exlr8-v2 or exlr8-v4)')
	}
	return fmt
}

// exlr8_scheme_from_metadata validates the optional v4 scheme marker. v2 files
// predate scheme; v4 files must carry one of the two defined scheme strings.
pub fn exlr8_scheme_from_metadata(metadata map[string]string) !string {
	fmt := exlr8_format_from_metadata(metadata)!
	scheme := metadata['scheme'] or { '' }
	if scheme.len == 0 {
		if fmt == exlr8_format_v4 {
			return error('EXLR8: exlr8-v4 safetensors metadata has no scheme')
		}
		return ''
	}
	if scheme != exlr8_scheme_trellis_v4 && scheme != exlr8_scheme_native_v4 {
		return error('EXLR8: unsupported scheme ${scheme}')
	}
	return scheme
}

// exlr8_is_exlr8_metadata is the content-detection predicate for a safetensors
// metadata map (extension alone cannot identify EXLR8).
pub fn exlr8_is_exlr8_metadata(metadata map[string]string) bool {
	fmt := metadata['format'] or { '' }
	return exlr8_is_format_name(fmt)
}

pub fn exlr8_check_manifest_format(fmt string) ! {
	if fmt != exlr8_manifest_format_v2 && fmt != exlr8_manifest_format_v4 {
		return error('EXLR8: manifest format ${fmt} is not exlr8-v2-manifest or exlr8-v4-manifest')
	}
}

pub fn exlr8_is_known_codebook(name string) bool {
	return exlr8_codebook_known(name)
}

pub fn exlr8_codebook_base(name string) string {
	if name.ends_with('-f16') {
		return name[..name.len - 4]
	}
	return name
}

pub fn exlr8_is_pair_codebook(name string) bool {
	base := exlr8_codebook_base(name)
	return base == 'pmcgx' || base == 'pmul1x'
}

pub fn exlr8_is_quad_codebook(name string) bool {
	return name == 'q7x'
}

fn exlr8_cb_multipliers(name string) []string {
	return match exlr8_codebook_base(name) {
		'mcg' { ['0xcbac1fed'] }
		'mul1' { ['0x83dcd12d'] }
		'pmcgx' { ['0xcbac1fed', '0xbca14c51'] }
		'pmul1x', 'q7x' { ['0x13755ec1', '0xf8d9b559'] }
		else { []string{} }
	}
}

// exlr8_check_codebook_text enforces the `codebook` metadata string: its first
// whitespace token names the codebook and every required multiplier appears.
pub fn exlr8_check_codebook_text(name string, text string) ! {
	if !exlr8_is_known_codebook(name) {
		return error('EXLR8: codebook ${name} is not supported')
	}
	clean := text.replace(',', ' ')
	mut first := ''
	for tok in clean.fields() {
		first = tok
		break
	}
	if first != name {
		return error('EXLR8: codebook metadata "${text}" does not name ${name}')
	}
	low := text.to_lower()
	for m in exlr8_cb_multipliers(name) {
		if !low.contains(m) {
			return error('EXLR8: codebook metadata "${text}" does not name multiplier ${m}')
		}
	}
}

// Compatibility aliases used by the manifest/loader layer.
pub fn exlr8_codebook_known(cb string) bool {
	base := exlr8_codebook_base(cb)
	if base !in ['mcg', 'mul1', 'pmcgx', 'pmul1x', 'q7x'] {
		return false
	}
	if cb.ends_with('-f16') {
		return base != 'q7x'
	}
	return base == cb
}

pub fn exlr8_native_store_known(store string) bool {
	return exlr8_is_native_store(store)
}

// exlr8_check_width_k accepts K as f32 (quarter-bit increments only) and
// delegates to the exact k4 integer validator.
pub fn exlr8_check_width_k(k f32, cb string) ! {
	kf := f64(k)
	if math.is_nan(kf) || math.is_inf(kf, 0) {
		return error('EXLR8: width K${k} is not a quarter-bit increment')
	}
	scaled := kf * 4.0
	if math.is_nan(scaled) || math.is_inf(scaled, 0) || scaled < -1e9 || scaled > 1e9 {
		return error('EXLR8: width K${k} is out of range')
	}
	rounded := math.round(scaled)
	if math.abs(scaled - rounded) > 1e-6 {
		return error('EXLR8: width K${k} is not a quarter-bit increment')
	}
	exlr8_check_width(int(rounded), cb)!
}

// ------------------------------------------------------------------ widths
// Widths are represented in quarter-bit units (k4 = 4*K) so half and quarter
// widths stay exact: k4=2 is K0.5, k4=3 is K0.75, k4=18 is K4.5, k4=24 is K6.

pub fn exlr8_parse_width(text string) !int {
	t := text.trim_space()
	if t.len == 0 {
		return error('EXLR8: empty width')
	}
	mut ip := t
	mut fp := ''
	mut dot := -1
	if found := t.index('.') {
		dot = found
	}
	if dot >= 0 {
		if dot == 0 || dot == t.len - 1 {
			return error('EXLR8: malformed width "${text}"')
		}
		if t[dot + 1..].contains('.') {
			return error('EXLR8: malformed width "${text}"')
		}
		ip = t[..dot]
		fp = t[dot + 1..]
	}
	for c in ip {
		if c < `0` || c > `9` {
			return error('EXLR8: malformed width "${text}"')
		}
	}
	mut whole := 0
	for c in ip {
		whole = whole * 10 + int(c - `0`)
		if whole > 1024 {
			return error('EXLR8: width out of range "${text}"')
		}
	}
	mut frac := 0
	if fp.len > 0 {
		if fp.len > 2 {
			return error('EXLR8: width precision must be at most two decimals: "${text}"')
		}
		for c in fp {
			if c < `0` || c > `9` {
				return error('EXLR8: malformed width "${text}"')
			}
		}
		if fp.len == 1 {
			frac = match fp[0] {
				`0` { 0 }
				`5` { 2 }
				else { return error('EXLR8: width "${text}" is not a quarter-bit increment') }
			}
		} else {
			frac = match fp {
				'00' { 0 }
				'25' { 1 }
				'50' { 2 }
				'75' { 3 }
				else { return error('EXLR8: width "${text}" is not a quarter-bit increment') }
			}
		}
	}
	k4 := whole * 4 + frac
	if k4 <= 0 {
		return error('EXLR8: width must be positive: "${text}"')
	}
	return k4
}

pub fn exlr8_width_name(k4 int) string {
	if k4 <= 0 {
		return ''
	}
	whole := k4 / 4
	rem := k4 % 4
	if rem == 0 {
		return 'k${whole}'
	}
	frac := match rem {
		1 { '25' }
		2 { '5' }
		3 { '75' }
		else { '' }
	}
	return 'k${whole}p${frac}'
}

pub fn exlr8_name_width(name string) !int {
	if name.len < 2 || name[0] != `k` {
		return error('EXLR8: invalid width name ${name}')
	}
	rest := name[1..]
	mut ip := rest
	mut fp := ''
	mut p := -1
	if found := rest.index('p') {
		p = found
	}
	if p >= 0 {
		if p == 0 || p == rest.len - 1 {
			return error('EXLR8: invalid width name ${name}')
		}
		if rest[p + 1..].contains('p') {
			return error('EXLR8: invalid width name ${name}')
		}
		ip = rest[..p]
		fp = rest[p + 1..]
	}
	for c in ip {
		if c < `0` || c > `9` {
			return error('EXLR8: invalid width name ${name}')
		}
	}
	mut whole := 0
	for c in ip {
		if whole > 1000 {
			return error('EXLR8: width name ${name} out of range')
		}
		whole = whole * 10 + int(c - `0`)
	}
	if whole > 1000 {
		return error('EXLR8: width name ${name} out of range')
	}
	fr := if fp.len == 0 {
		0
	} else {
		match fp {
			'25' { 1 }
			'5' { 2 }
			'75' { 3 }
			else { return error('EXLR8: invalid width name ${name}') }
		}
	}
	k4 := whole * 4 + fr
	if exlr8_width_name(k4) != name {
		return error('EXLR8: non-canonical width name ${name}')
	}
	return k4
}

pub fn exlr8_parse_width_list(text string) ![]int {
	mut out := []int{}
	for item in text.split(',') {
		t := item.trim_space()
		if t.len == 0 {
			return error('EXLR8: empty item in width list "${text}"')
		}
		out << exlr8_parse_width(t)!
	}
	if out.len == 0 {
		return error('EXLR8: empty width list')
	}
	return out
}

pub fn exlr8_check_width(k4 int, codebook string) ! {
	if !exlr8_is_known_codebook(codebook) {
		return error('EXLR8: codebook ${codebook} is not supported')
	}
	if exlr8_is_quad_codebook(codebook) {
		if k4 != 3 && k4 != 4 && k4 != 5 {
			return error('EXLR8: q7x has no width K${f64(k4) / 4.0}')
		}
		return
	}
	pair := exlr8_is_pair_codebook(codebook)
	f16 := codebook.ends_with('-f16')
	top := if f16 { 24 } else { 20 }
	step := if pair { 2 } else { 4 }
	if (k4 < step || k4 > top) || (k4 % step) != 0 {
		return error('EXLR8: codebook ${codebook} has no width K${f64(k4) / 4.0}')
	}
}

// exlr8_legacy_width maps K to record field 3: K, or -2K for half widths, 0 for
// quarter widths (K0.75/K1.25 have no legacy value).
pub fn exlr8_legacy_width(k4 int) i64 {
	if k4 % 4 == 0 {
		return i64(k4 / 4)
	}
	if k4 % 2 == 0 {
		return -i64(k4 / 2)
	}
	return 0
}

// exlr8_legacy_width_to_k4 is record_value() from the reference loader.
pub fn exlr8_legacy_width_to_k4(v i64) !int {
	if v < -12 || v > 6 {
		return error('EXLR8: legacy width ${v} out of range [-12, 6]')
	}
	if v >= 0 {
		return int(v) * 4
	}
	// -2K => K in half units => k4 = -2*v
	return int(-v) * 2
}

// --------------------------------------------------------- dense formats

pub fn exlr8_parse_dense_format(text string) !Exlr8DenseFormat {
	if text.starts_with('trellis ') {
		wn := text['trellis '.len..]
		k4 := exlr8_name_width(wn)!
		return Exlr8DenseFormat{
			kind:     .trellis
			width_k4: k4
			text:     text
		}
	}
	if text.starts_with('row-trellis ') {
		wn := text['row-trellis '.len..]
		k4 := exlr8_name_width(wn)!
		return Exlr8DenseFormat{
			kind:     .row_trellis
			width_k4: k4
			text:     text
		}
	}
	if text.starts_with('int8 g') {
		g := text['int8 g'.len..]
		if g !in ['16', '32', '64', '128'] {
			return error('EXLR8: unsupported int8 group format "${text}"')
		}
		return Exlr8DenseFormat{
			kind:  .int8_g
			group: g.int()
			text:  text
		}
	}
	kind := match text {
		'int4 g32' { Exlr8DenseKind.int4_g32 }
		'mxfp8' { Exlr8DenseKind.mxfp8 }
		'fp8 b128' { Exlr8DenseKind.fp8_b128 }
		'fp8 b32' { Exlr8DenseKind.fp8_b32 }
		'fp8 row' { Exlr8DenseKind.fp8_row }
		'bf16' { Exlr8DenseKind.bf16 }
		'fp32' { Exlr8DenseKind.fp32 }
		else { return error('EXLR8: dense format string "${text}" is not supported') }
	}
	return Exlr8DenseFormat{
		kind: kind
		text: text
	}
}

pub fn exlr8_dense_kind_code(kind Exlr8DenseKind) int {
	return match kind {
		.trellis { 1 }
		.int4_g32 { 2 }
		.mxfp8 { 3 }
		.fp8_b128 { 4 }
		.fp8_row { 5 }
		.bf16 { 6 }
		.fp32 { 7 }
		.fp8_b32 { 8 }
		.row_trellis { 9 }
		.int8_g { 10 }
	}
}

pub fn exlr8_dense_kind_from_legacy(code int) !Exlr8DenseKind {
	return match code {
		1 { Exlr8DenseKind.trellis }
		2 { Exlr8DenseKind.int4_g32 }
		3 { Exlr8DenseKind.mxfp8 }
		4 { Exlr8DenseKind.fp8_b128 }
		5 { Exlr8DenseKind.fp8_row }
		6 { Exlr8DenseKind.bf16 }
		7 { Exlr8DenseKind.fp32 }
		8 { Exlr8DenseKind.fp8_b32 }
		9 { Exlr8DenseKind.row_trellis }
		else { return error('EXLR8: dense legacy format ${code} is not supported') }
	}
}

pub fn exlr8_dense_legacy_code(kind Exlr8DenseKind) int {
	if kind == .int8_g {
		return 0
	}
	return exlr8_dense_kind_code(kind)
}

pub fn exlr8_parse_side(text string) !Exlr8Side {
	return match text {
		'replicated' { Exlr8Side.replicated }
		'out' { Exlr8Side.output }
		'in' { Exlr8Side.input }
		else { return error('EXLR8: invalid matrix side "${text}"') }
	}
}

pub fn exlr8_side_code(side Exlr8Side) int {
	return match side {
		.replicated { 0 }
		.output { 1 }
		.input { 2 }
	}
}

pub fn exlr8_parse_solve(text string) !Exlr8Solve {
	return match text {
		'copy', 'rtn' { Exlr8Solve.rtn }
		'hessian' { Exlr8Solve.hessian }
		else { return error('EXLR8: invalid matrix solve "${text}"') }
	}
}

pub fn exlr8_solve_code(solve Exlr8Solve) int {
	return match solve {
		.rtn { 0 }
		.hessian { 1 }
	}
}

pub fn exlr8_is_native_store(name string) bool {
	return name == exlr8_native_mxfp4 || name == exlr8_native_fp8b32
}

pub fn exlr8_is_mixing_level(level string) bool {
	return level == 'none' || level == 'width' || level == 'expert'
}

// exlr8_validate_trellis_requirement validates one `requires.trellis` item:
// "<width name> <codebook>".
pub fn exlr8_validate_trellis_requirement(item string) ! {
	parts := item.fields()
	if parts.len != 2 {
		return error('EXLR8: requires.trellis entry "${item}" must be "<width name> <codebook>"')
	}
	if !exlr8_is_known_codebook(parts[1]) {
		return error('EXLR8: requires.trellis ${item}: codebook ${parts[1]} is not supported')
	}
	k4 := exlr8_name_width(parts[0])!
	exlr8_check_width(k4, parts[1])!
}

// exlr8_parse_codebook_list parses mixed-file `codebooks` metadata (entries
// separated by ";", each entry like a single-file codebook string).
pub fn exlr8_parse_codebook_list(text string) ![]string {
	mut out := []string{}
	for entry in text.split(';') {
		e := entry.trim_space()
		if e.len == 0 {
			continue
		}
		clean := e.replace(',', ' ')
		mut first := ''
		for tok in clean.fields() {
			first = tok
			break
		}
		exlr8_check_codebook_text(first, e)!
		out << first
	}
	if out.len == 0 {
		return error('EXLR8: empty codebooks metadata')
	}
	return out
}
