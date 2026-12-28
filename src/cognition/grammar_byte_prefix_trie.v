module cognition

import math.bits

// ============================================================================
// Pre-Compile Grammar DoS Limits & Unsupported Schema Keyword Reject-List
// ============================================================================

pub const max_grammar_bytes = 65536
pub const max_schema_depth = 16
pub const max_schema_traversal_depth = 128
pub const max_schema_nodes = 16384
pub const max_regex_len = 4096
pub const max_ebnf_len = 8192

pub enum GrammarLimitErrorKind {
	none
	grammar_bytes_exceeded
	schema_depth_exceeded
	schema_traversal_depth_exceeded
	schema_nodes_exceeded
	regex_len_exceeded
	ebnf_len_exceeded
	unsupported_keyword
	external_ref_rejected
	cyclic_ref_rejected
	invalid_json_schema
}

pub struct GrammarLimits {
pub:
	max_bytes           int = max_grammar_bytes
	max_depth           int = max_schema_depth
	max_traversal_depth int = max_schema_traversal_depth
	max_nodes           int = max_schema_nodes
	max_regex           int = max_regex_len
	max_ebnf            int = max_ebnf_len
}

pub struct GrammarValidationError {
pub:
	kind    GrammarLimitErrorKind = .none
	code    string
	param   string
	message string
	limit   int
	actual  int
}

pub struct GrammarValidationResult {
pub:
	ok                  bool
	err                 GrammarValidationError
	nodes_visited       int
	max_semantic_depth  int
	max_traversal_depth int
}

fn escape_envelope_str(s string) string {
	mut out := []u8{cap: s.len}
	for i := 0; i < s.len; i++ {
		ch := s[i]
		match ch {
			`"` {
				out << `\\`
				out << `"`
			}
			`\\` {
				out << `\\`
				out << `\\`
			}
			`\n` {
				out << `\\`
				out << `n`
			}
			`\r` {
				out << `\\`
				out << `r`
			}
			`\t` {
				out << `\\`
				out << `t`
			}
			else {
				out << ch
			}
		}
	}
	return out.bytestr()
}

// format_error_envelope formats a GrammarValidationError as a structured JSON error payload.
pub fn (e GrammarValidationError) format_error_envelope() string {
	code := escape_envelope_str(e.code)
	param := escape_envelope_str(e.param)
	msg := escape_envelope_str(e.message)
	return '{"error":{"type":"invalid_request_error","code":"${code}","param":"${param}","message":"${msg}"}}'
}

// is_unsupported_schema_keyword returns true for JSON Schema keywords that cannot be
// faithfully lowered into a finite grammar and must fail closed instead of silently weakening.
@[inline]
pub fn is_unsupported_schema_keyword(key string) bool {
	return key == '\$dynamicRef' || key == 'if' || key == 'then' || key == 'else'
		|| key == 'unevaluatedProperties' || key == 'dependentSchemas'
}

// validate_regex_grammar enforces byte-size and regex-length DoS caps before compilation.
pub fn validate_regex_grammar(pattern string, limits GrammarLimits) GrammarValidationResult {
	if pattern.len > limits.max_bytes {
		return GrammarValidationResult{
			ok:  false
			err: GrammarValidationError{
				kind:    .grammar_bytes_exceeded
				code:    'grammar_limit_exceeded'
				param:   'regex'
				message: 'grammar payload exceeds max_grammar_bytes (${pattern.len} > ${limits.max_bytes})'
				limit:   limits.max_bytes
				actual:  pattern.len
			}
		}
	}
	if pattern.len > limits.max_regex {
		return GrammarValidationResult{
			ok:  false
			err: GrammarValidationError{
				kind:    .regex_len_exceeded
				code:    'grammar_limit_exceeded'
				param:   'regex'
				message: 'regex length exceeds max_regex_len (${pattern.len} > ${limits.max_regex})'
				limit:   limits.max_regex
				actual:  pattern.len
			}
		}
	}
	return GrammarValidationResult{
		ok: true
	}
}

// validate_ebnf_grammar enforces byte-size and EBNF/GBNF-length DoS caps before compilation.
pub fn validate_ebnf_grammar(ebnf string, limits GrammarLimits) GrammarValidationResult {
	if ebnf.len > limits.max_bytes {
		return GrammarValidationResult{
			ok:  false
			err: GrammarValidationError{
				kind:    .grammar_bytes_exceeded
				code:    'grammar_limit_exceeded'
				param:   'grammar'
				message: 'grammar payload exceeds max_grammar_bytes (${ebnf.len} > ${limits.max_bytes})'
				limit:   limits.max_bytes
				actual:  ebnf.len
			}
		}
	}
	if ebnf.len > limits.max_ebnf {
		return GrammarValidationResult{
			ok:  false
			err: GrammarValidationError{
				kind:    .ebnf_len_exceeded
				code:    'grammar_limit_exceeded'
				param:   'grammar'
				message: 'EBNF grammar length exceeds max_ebnf_len (${ebnf.len} > ${limits.max_ebnf})'
				limit:   limits.max_ebnf
				actual:  ebnf.len
			}
		}
	}
	return GrammarValidationResult{
		ok: true
	}
}

struct SchemaGuardScanner {
	s      string
	limits GrammarLimits
mut:
	p              int
	nodes          int
	max_sem_depth  int
	max_trav_depth int
	ref_edges      map[string][]string
	failed         bool
	err            GrammarValidationError
}

@[inline]
fn (mut sc SchemaGuardScanner) skip_ws() {
	for sc.p < sc.s.len {
		ch := sc.s[sc.p]
		if ch == ` ` || ch == `\t` || ch == `\n` || ch == `\r` {
			sc.p++
		} else {
			break
		}
	}
}

fn (mut sc SchemaGuardScanner) fail(kind GrammarLimitErrorKind, code string, param string, msg string, limit int, actual int) {
	if !sc.failed {
		sc.failed = true
		sc.err = GrammarValidationError{
			kind:    kind
			code:    code
			param:   param
			message: msg
			limit:   limit
			actual:  actual
		}
	}
}

fn (mut sc SchemaGuardScanner) read_json_string(path string) string {
	sc.skip_ws()
	if sc.p >= sc.s.len || sc.s[sc.p] != `"` {
		sc.fail(.invalid_json_schema, 'invalid_schema', path, 'expected JSON string', 0, sc.p)
		return ''
	}
	sc.p++
	start := sc.p
	mut has_esc := false
	for sc.p < sc.s.len {
		ch := sc.s[sc.p]
		if ch == `"` {
			res := sc.s[start..sc.p]
			sc.p++
			return res
		}
		if ch == `\\` {
			has_esc = true
			break
		}
		if ch < 0x20 {
			sc.fail(.invalid_json_schema, 'invalid_schema', path, 'unescaped control byte in string',
				0, int(ch))
			return ''
		}
		sc.p++
	}
	if !has_esc {
		sc.fail(.invalid_json_schema, 'invalid_schema', path, 'unterminated JSON string', 0, sc.p)
		return ''
	}
	mut out := []u8{cap: 32}
	for i := start; i < sc.p; i++ {
		out << sc.s[i]
	}
	for sc.p < sc.s.len {
		ch := sc.s[sc.p]
		sc.p++
		if ch == `"` {
			return out.bytestr()
		}
		if ch != `\\` {
			out << ch
			continue
		}
		if sc.p >= sc.s.len {
			sc.fail(.invalid_json_schema, 'invalid_schema', path, 'unterminated escape sequence',
				0, sc.p)
			return ''
		}
		esc := sc.s[sc.p]
		sc.p++
		match esc {
			`"`, `\\`, `/` {
				out << esc
			}
			`b` {
				out << 0x08
			}
			`f` {
				out << 0x0c
			}
			`n` {
				out << `\n`
			}
			`r` {
				out << `\r`
			}
			`t` {
				out << `\t`
			}
			`u` {
				if sc.p + 4 > sc.s.len {
					sc.fail(.invalid_json_schema, 'invalid_schema', path, 'truncated \\u escape',
						0, sc.p)
					return ''
				}
				sc.p += 4
				out << `?`
			}
			else {
				sc.fail(.invalid_json_schema, 'invalid_schema', path, 'invalid escape sequence',
					0, int(esc))
				return ''
			}
		}
	}
	sc.fail(.invalid_json_schema, 'invalid_schema', path, 'unterminated JSON string', 0, sc.p)
	return ''
}

fn (mut sc SchemaGuardScanner) bump_node(path string) bool {
	sc.nodes++
	if sc.nodes > sc.limits.max_nodes {
		sc.fail(.schema_nodes_exceeded, 'grammar_limit_exceeded', path, 'schema node count exceeds max_schema_nodes (${sc.nodes} > ${sc.limits.max_nodes})',
			sc.limits.max_nodes, sc.nodes)
		return false
	}
	return true
}

fn (mut sc SchemaGuardScanner) parse_value(path string, owner_ptr string, trav_depth int, sem_depth int, in_schema bool, map_child_schema bool, map_is_defs bool) {
	if sc.failed {
		return
	}
	if !sc.bump_node(path) {
		return
	}
	if trav_depth > sc.max_trav_depth {
		sc.max_trav_depth = trav_depth
	}
	if trav_depth > sc.limits.max_traversal_depth {
		sc.fail(.schema_traversal_depth_exceeded, 'grammar_limit_exceeded', path, 'schema traversal depth exceeds max_schema_traversal_depth (${trav_depth} > ${sc.limits.max_traversal_depth})',
			sc.limits.max_traversal_depth, trav_depth)
		return
	}
	if sem_depth > sc.max_sem_depth {
		sc.max_sem_depth = sem_depth
	}
	if sem_depth > sc.limits.max_depth {
		sc.fail(.schema_depth_exceeded, 'grammar_limit_exceeded', path, 'schema semantic depth exceeds max_schema_depth (${sem_depth} > ${sc.limits.max_depth})',
			sc.limits.max_depth, sem_depth)
		return
	}

	sc.skip_ws()
	if sc.p >= sc.s.len {
		sc.fail(.invalid_json_schema, 'invalid_schema', path, 'unexpected EOF in JSON schema',
			0, sc.p)
		return
	}
	ch := sc.s[sc.p]
	if ch == `{` {
		sc.p++
		sc.skip_ws()
		if sc.p < sc.s.len && sc.s[sc.p] == `}` {
			sc.p++
			return
		}
		for !sc.failed {
			sc.skip_ws()
			key := sc.read_json_string(path)
			if sc.failed {
				return
			}
			sc.skip_ws()
			if sc.p >= sc.s.len || sc.s[sc.p] != `:` {
				sc.fail(.invalid_json_schema, 'invalid_schema', path, 'expected : after object key',
					0, sc.p)
				return
			}
			sc.p++
			child_path := if path.len == 0 { key } else { '${path}.${key}' }

			if in_schema && is_unsupported_schema_keyword(key) {
				sc.fail(.unsupported_keyword, 'unsupported_field', child_path, 'unsupported JSON Schema keyword: ${key}',
					0, 0)
				return
			}

			if in_schema && key == '\$ref' {
				sc.skip_ws()
				ref_val := sc.read_json_string(child_path)
				if sc.failed {
					return
				}
				if !sc.bump_node(child_path) {
					return
				}
				if ref_val != '#' && !ref_val.starts_with('#/') {
					sc.fail(.external_ref_rejected, 'unsupported_field', child_path, 'external \$ref URI is not allowed: ${ref_val}',
						0, 0)
					return
				}
				sc.ref_edges[owner_ptr] << ref_val
			} else if map_child_schema {
				next_owner := if map_is_defs { '${owner_ptr}/${key}' } else { owner_ptr }
				next_sem := if map_is_defs { sem_depth } else { sem_depth + 1 }
				sc.parse_value(child_path, next_owner, trav_depth + 1, next_sem, true,
					false, false)
			} else if in_schema {
				if key == 'properties' || key == 'patternProperties' {
					sc.parse_value(child_path, owner_ptr, trav_depth + 1, sem_depth, false,
						true, false)
				} else if key == '\$defs' || key == 'definitions' {
					defs_ptr := '#/${key}'
					sc.parse_value(child_path, defs_ptr, trav_depth + 1, sem_depth, false,
						true, true)
				} else if key == 'items' || key == 'additionalProperties' || key == 'not' {
					sc.parse_value(child_path, owner_ptr, trav_depth + 1, sem_depth + 1,
						true, false, false)
				} else if key == 'oneOf' || key == 'anyOf' || key == 'allOf'
					|| key == 'prefixItems' {
					sc.parse_schema_array(child_path, owner_ptr, trav_depth + 1, sem_depth + 1)
				} else {
					sc.parse_value(child_path, owner_ptr, trav_depth + 1, sem_depth, false,
						false, false)
				}
			} else {
				sc.parse_value(child_path, owner_ptr, trav_depth + 1, sem_depth, false,
					false, false)
			}

			if sc.failed {
				return
			}
			sc.skip_ws()
			if sc.p < sc.s.len && sc.s[sc.p] == `,` {
				sc.p++
				continue
			}
			if sc.p < sc.s.len && sc.s[sc.p] == `}` {
				sc.p++
				return
			}
			sc.fail(.invalid_json_schema, 'invalid_schema', path, 'expected , or } in object',
				0, sc.p)
			return
		}
		return
	}
	if ch == `[` {
		sc.p++
		sc.skip_ws()
		if sc.p < sc.s.len && sc.s[sc.p] == `]` {
			sc.p++
			return
		}
		mut idx := 0
		for !sc.failed {
			elem_path := '${path}[${idx}]'
			sc.parse_value(elem_path, owner_ptr, trav_depth + 1, sem_depth, false, false,
				false)
			if sc.failed {
				return
			}
			idx++
			sc.skip_ws()
			if sc.p < sc.s.len && sc.s[sc.p] == `,` {
				sc.p++
				continue
			}
			if sc.p < sc.s.len && sc.s[sc.p] == `]` {
				sc.p++
				return
			}
			sc.fail(.invalid_json_schema, 'invalid_schema', path, 'expected , or ] in array',
				0, sc.p)
			return
		}
		return
	}
	if ch == `"` {
		_ = sc.read_json_string(path)
		return
	}
	// Primitive literal (number, true, false, null)
	start := sc.p
	for sc.p < sc.s.len {
		c := sc.s[sc.p]
		if c == `,` || c == `}` || c == `]` || c == ` ` || c == `\t` || c == `\n` || c == `\r` {
			break
		}
		sc.p++
	}
	if sc.p == start {
		sc.fail(.invalid_json_schema, 'invalid_schema', path, 'unexpected token in JSON schema',
			0, sc.p)
	}
}

fn (mut sc SchemaGuardScanner) parse_schema_array(path string, owner_ptr string, trav_depth int, sem_depth int) {
	if sc.failed {
		return
	}
	if !sc.bump_node(path) {
		return
	}
	if trav_depth > sc.max_trav_depth {
		sc.max_trav_depth = trav_depth
	}
	if trav_depth > sc.limits.max_traversal_depth {
		sc.fail(.schema_traversal_depth_exceeded, 'grammar_limit_exceeded', path, 'schema traversal depth exceeds max_schema_traversal_depth (${trav_depth} > ${sc.limits.max_traversal_depth})',
			sc.limits.max_traversal_depth, trav_depth)
		return
	}
	sc.skip_ws()
	if sc.p >= sc.s.len || sc.s[sc.p] != `[` {
		sc.fail(.invalid_json_schema, 'invalid_schema', path, 'expected JSON array for combinator',
			0, sc.p)
		return
	}
	sc.p++
	sc.skip_ws()
	if sc.p < sc.s.len && sc.s[sc.p] == `]` {
		sc.p++
		return
	}
	mut idx := 0
	for !sc.failed {
		elem_path := '${path}[${idx}]'
		sc.parse_value(elem_path, owner_ptr, trav_depth + 1, sem_depth, true, false, false)
		if sc.failed {
			return
		}
		idx++
		sc.skip_ws()
		if sc.p < sc.s.len && sc.s[sc.p] == `,` {
			sc.p++
			continue
		}
		if sc.p < sc.s.len && sc.s[sc.p] == `]` {
			sc.p++
			return
		}
		sc.fail(.invalid_json_schema, 'invalid_schema', path, 'expected , or ] in schema array',
			0, sc.p)
		return
	}
}

fn ref_graph_has_cycle_dfs(node string, edges map[string][]string, mut color map[string]u8) (bool, string) {
	color[node] = 1
	if nbrs := edges[node] {
		for nxt in nbrs {
			c := color[nxt] or { u8(0) }
			if c == 1 {
				return true, nxt
			}
			if c == 0 {
				has_cyc, cyc_target := ref_graph_has_cycle_dfs(nxt, edges, mut color)
				if has_cyc {
					return true, cyc_target
				}
			}
		}
	}
	color[node] = 2
	return false, ''
}

// validate_json_schema_grammar enforces all pre-compile DoS limits (bytes, semantic depth,
// traversal depth, total nodes), rejects unsupported keywords with exact JSON paths,
// rejects external $ref URIs, and rejects circular $ref graphs.
pub fn validate_json_schema_grammar(schema_json string, limits GrammarLimits) GrammarValidationResult {
	if schema_json.len > limits.max_bytes {
		return GrammarValidationResult{
			ok:  false
			err: GrammarValidationError{
				kind:    .grammar_bytes_exceeded
				code:    'grammar_limit_exceeded'
				param:   'schema'
				message: 'schema payload exceeds max_grammar_bytes (${schema_json.len} > ${limits.max_bytes})'
				limit:   limits.max_bytes
				actual:  schema_json.len
			}
		}
	}
	mut sc := SchemaGuardScanner{
		s:         schema_json
		limits:    limits
		ref_edges: map[string][]string{}
	}
	sc.parse_value('$', '#', 0, 0, true, false, false)
	if sc.failed {
		return GrammarValidationResult{
			ok:                  false
			err:                 sc.err
			nodes_visited:       sc.nodes
			max_semantic_depth:  sc.max_sem_depth
			max_traversal_depth: sc.max_trav_depth
		}
	}
	sc.skip_ws()
	if sc.p != sc.s.len {
		return GrammarValidationResult{
			ok:  false
			err: GrammarValidationError{
				kind:    .invalid_json_schema
				code:    'invalid_schema'
				param:   '$'
				message: 'trailing bytes after JSON schema root'
				actual:  sc.p
			}
		}
	}
	// Cycle check over collected internal $ref edges.
	mut color := map[string]u8{}
	for src, _ in sc.ref_edges {
		if (color[src] or { u8(0) }) == 0 {
			has_cyc, cyc_target := ref_graph_has_cycle_dfs(src, sc.ref_edges, mut color)
			if has_cyc {
				return GrammarValidationResult{
					ok:                  false
					err:                 GrammarValidationError{
						kind:    .cyclic_ref_rejected
						code:    'unsupported_field'
						param:   cyc_target
						message: 'circular \$ref cycle detected involving ${cyc_target}'
					}
					nodes_visited:       sc.nodes
					max_semantic_depth:  sc.max_sem_depth
					max_traversal_depth: sc.max_trav_depth
				}
			}
		}
	}
	return GrammarValidationResult{
		ok:                  true
		nodes_visited:       sc.nodes
		max_semantic_depth:  sc.max_sem_depth
		max_traversal_depth: sc.max_trav_depth
	}
}

// ============================================================================
// Byte-Level TokenizerPrefixTree with [4]u64 Mask-Intersection DFS & O(L) Forced Match
// ============================================================================

pub struct PrefixTrieNode {
pub:
	token_start int
	token_end   int
	child_mask  [4]u64
	child_start int
}

pub struct TokenizerPrefixTree {
pub:
	vocab_size  int
	nodes       []PrefixTrieNode
	token_ids   []u32
	child_nodes []int
}

struct TrieBuildNode {
mut:
	tokens   []u32
	children map[u8]int
}

// new_tokenizer_prefix_tree constructs a compact CSR byte-level prefix trie over `vocab`
// where each node stores a 256-bit `[4]u64` child bitmap and popcount-indexed child array.
pub fn new_tokenizer_prefix_tree(vocab []string) TokenizerPrefixTree {
	mut raw := []TrieBuildNode{cap: vocab.len + 1}
	raw << TrieBuildNode{
		tokens:   []u32{}
		children: map[u8]int{}
	}
	for id, tok in vocab {
		if tok.len == 0 {
			continue
		}
		mut cur := 0
		for i := 0; i < tok.len; i++ {
			b := tok[i]
			if nxt := raw[cur].children[b] {
				cur = nxt
			} else {
				new_idx := raw.len
				raw << TrieBuildNode{
					tokens:   []u32{}
					children: map[u8]int{}
				}
				raw[cur].children[b] = new_idx
				cur = new_idx
			}
		}
		raw[cur].tokens << u32(id)
	}

	mut nodes := []PrefixTrieNode{cap: raw.len}
	mut flat_tokens := []u32{cap: vocab.len}
	mut flat_children := []int{cap: raw.len}

	for n in raw {
		tok_start := flat_tokens.len
		for tid in n.tokens {
			flat_tokens << tid
		}
		tok_end := flat_tokens.len

		mut cmask := [4]u64{}
		mut keys := []u8{cap: n.children.len}
		for k, _ in n.children {
			keys << k
			cmask[k >> 6] |= u64(1) << u64(k & 63)
		}
		keys.sort()

		ch_start := flat_children.len
		for k in keys {
			flat_children << n.children[k]
		}
		nodes << PrefixTrieNode{
			token_start: tok_start
			token_end:   tok_end
			child_mask:  cmask
			child_start: ch_start
		}
	}

	return TokenizerPrefixTree{
		vocab_size:  vocab.len
		nodes:       nodes
		token_ids:   flat_tokens
		child_nodes: flat_children
	}
}

// child_for_byte returns the child node index for outgoing byte `b`, or -1 if absent, in O(1) via popcount.
@[inline]
pub fn (t &TokenizerPrefixTree) child_for_byte(node_idx int, b u8) int {
	if node_idx < 0 || node_idx >= t.nodes.len {
		return -1
	}
	node := t.nodes[node_idx]
	w := int(b >> 6)
	bit := u64(b & 63)
	if ((node.child_mask[w] >> bit) & u64(1)) == 0 {
		return -1
	}
	mut rank := 0
	for wi := 0; wi < w; wi++ {
		rank += bits.ones_count_64(node.child_mask[wi])
	}
	if bit > 0 {
		lower_mask := (u64(1) << bit) - u64(1)
		rank += bits.ones_count_64(node.child_mask[w] & lower_mask)
	}
	return t.child_nodes[node.child_start + rank]
}

// node_token_ids returns the vocabulary token IDs terminating at `node_idx`.
pub fn (t &TokenizerPrefixTree) node_token_ids(node_idx int) []u32 {
	if node_idx < 0 || node_idx >= t.nodes.len {
		return []u32{}
	}
	node := t.nodes[node_idx]
	if node.token_end <= node.token_start {
		return []u32{}
	}
	return t.token_ids[node.token_start..node.token_end]
}

// intersect_byte_mask returns the bitwise intersection of `allowed` and `nodes[node_idx].child_mask`.
@[inline]
pub fn (t &TokenizerPrefixTree) intersect_byte_mask(node_idx int, allowed [4]u64) [4]u64 {
	if node_idx < 0 || node_idx >= t.nodes.len {
		return [4]u64{}
	}
	cm := t.nodes[node_idx].child_mask
	return [allowed[0] & cm[0], allowed[1] & cm[1], allowed[2] & cm[2], allowed[3] & cm[3]]!
}

@[inline]
fn set_byte_bit(mut m [4]u64, b u8) {
	m[b >> 6] |= u64(1) << u64(b & 63)
}

@[inline]
fn add_json_ws_bits(mut m [4]u64) {
	set_byte_bit(mut m, ` `)
	set_byte_bit(mut m, `\t`)
	set_byte_bit(mut m, `\n`)
	set_byte_bit(mut m, `\r`)
}

@[inline]
fn add_start_value_bits(mut m [4]u64, can_push bool) {
	if can_push {
		set_byte_bit(mut m, `{`)
		set_byte_bit(mut m, `[`)
	}
	set_byte_bit(mut m, `"`)
	set_byte_bit(mut m, `-`)
	for c := u8(`0`); c <= u8(`9`); c++ {
		set_byte_bit(mut m, c)
	}
	set_byte_bit(mut m, `t`)
	set_byte_bit(mut m, `f`)
	set_byte_bit(mut m, `n`)
}

@[inline]
fn add_post_value_delim_bits(mut m [4]u64, fsm &JsonGrammarFsm) {
	add_json_ws_bits(mut m)
	if fsm.depth > 0 {
		set_byte_bit(mut m, `,`)
		top := fsm.stack[fsm.depth - 1]
		if top == `{` {
			set_byte_bit(mut m, `}`)
		} else if top == `[` {
			set_byte_bit(mut m, `]`)
		}
	}
}

// json_fsm_allowed_bytes computes the exact 256-bit `[4]u64` admissible next-byte mask
// for `JsonGrammarFsm`, matching `JsonGrammarFsm.feed_byte` byte-for-byte.
pub fn json_fsm_allowed_bytes(fsm JsonGrammarFsm) [4]u64 {
	mut m := [4]u64{}
	if fsm.in_string {
		if fsm.unicode_hex_rem > 0 {
			if fsm.await_low_surrogate == 3 {
				if fsm.unicode_hex_rem == 4 {
					set_byte_bit(mut m, `d`)
					set_byte_bit(mut m, `D`)
					return m
				}
				if fsm.unicode_hex_rem == 3 {
					for c := u8(`c`); c <= u8(`f`); c++ {
						set_byte_bit(mut m, c)
					}
					for c := u8(`C`); c <= u8(`F`); c++ {
						set_byte_bit(mut m, c)
					}
					return m
				}
			} else if fsm.unicode_hex_rem == 1 && fsm.unicode_val >= 0x0dc0
				&& fsm.unicode_val <= 0x0dff {
				return m
			}
			for c := u8(`0`); c <= u8(`9`); c++ {
				set_byte_bit(mut m, c)
			}
			for c := u8(`a`); c <= u8(`f`); c++ {
				set_byte_bit(mut m, c)
			}
			for c := u8(`A`); c <= u8(`F`); c++ {
				set_byte_bit(mut m, c)
			}
			return m
		}
		if fsm.await_low_surrogate == 1 {
			set_byte_bit(mut m, `\\`)
			return m
		}
		if fsm.await_low_surrogate == 2 {
			set_byte_bit(mut m, `u`)
			return m
		}
		if fsm.escaped {
			set_byte_bit(mut m, `"`)
			set_byte_bit(mut m, `\\`)
			set_byte_bit(mut m, `/`)
			set_byte_bit(mut m, `b`)
			set_byte_bit(mut m, `f`)
			set_byte_bit(mut m, `n`)
			set_byte_bit(mut m, `r`)
			set_byte_bit(mut m, `t`)
			set_byte_bit(mut m, `u`)
			return m
		}
		// All bytes >= 0x20 are valid inside a JSON string (including `"` and `\`).
		m[0] = u64(0xffffffff00000000)
		m[1] = u64(0xffffffffffffffff)
		m[2] = u64(0xffffffffffffffff)
		m[3] = u64(0xffffffffffffffff)
		return m
	}

	if fsm.expect == .in_number {
		if !fsm.num.started {
			add_json_ws_bits(mut m)
			set_byte_bit(mut m, `-`)
		}
		if fsm.num.has_exp || fsm.num.has_dot || !fsm.num.leading_zero {
			for c := u8(`0`); c <= u8(`9`); c++ {
				set_byte_bit(mut m, c)
			}
		}
		if fsm.num.has_digit && !fsm.num.has_dot && !fsm.num.has_exp {
			set_byte_bit(mut m, `.`)
		}
		if fsm.num.has_digit && (!fsm.num.has_dot || fsm.num.has_frac_digit) && !fsm.num.has_exp {
			set_byte_bit(mut m, `e`)
			set_byte_bit(mut m, `E`)
		}
		if fsm.num.exp_sign_allowed {
			set_byte_bit(mut m, `+`)
			set_byte_bit(mut m, `-`)
		}
		if fsm.num.can_end() {
			add_post_value_delim_bits(mut m, &fsm)
		}
		return m
	}

	if fsm.expect == .in_literal {
		target := fsm.lit_target()
		if int(fsm.lit_pos) < target.len {
			set_byte_bit(mut m, target[fsm.lit_pos])
			return m
		}
		add_post_value_delim_bits(mut m, &fsm)
		return m
	}

	// Whitespace is always valid outside strings/numbers/incomplete literals.
	add_json_ws_bits(mut m)
	can_push := fsm.depth < json_pda_max_depth
	match fsm.expect {
		.expect_root {
			if can_push {
				set_byte_bit(mut m, `{`)
				set_byte_bit(mut m, `[`)
			}
		}
		.expect_obj_key_or_end {
			set_byte_bit(mut m, `"`)
			if fsm.depth > 0 && fsm.stack[fsm.depth - 1] == `{` {
				set_byte_bit(mut m, `}`)
			}
		}
		.expect_obj_key {
			set_byte_bit(mut m, `"`)
		}
		.expect_obj_colon {
			set_byte_bit(mut m, `:`)
		}
		.expect_value {
			add_start_value_bits(mut m, can_push)
		}
		.expect_arr_val_or_end {
			add_start_value_bits(mut m, can_push)
			if fsm.depth > 0 && fsm.stack[fsm.depth - 1] == `[` {
				set_byte_bit(mut m, `]`)
			}
		}
		.expect_comma_or_end {
			if fsm.depth > 0 {
				set_byte_bit(mut m, `,`)
				top := fsm.stack[fsm.depth - 1]
				if top == `{` {
					set_byte_bit(mut m, `}`)
				} else if top == `[` {
					set_byte_bit(mut m, `]`)
				}
			}
		}
		.done {}
		else {}
	}
	return m
}

struct TrieVisitCounter {
mut:
	count int
}

fn (t &TokenizerPrefixTree) dfs_json_mask(node_idx int, fsm &JsonGrammarFsm, guard &JsonDegenerationGuard, mut mask VocabBitmask, mut visited TrieVisitCounter) {
	visited.count++
	node := t.nodes[node_idx]
	for ti := node.token_start; ti < node.token_end; ti++ {
		mask.set_allowed(int(t.token_ids[ti]))
	}
	allowed := guard.filter_allowed_bytes(json_fsm_allowed_bytes(*fsm))
	inter := t.intersect_byte_mask(node_idx, allowed)
	for w := 0; w < 4; w++ {
		mut word := inter[w]
		for word != 0 {
			tz := bits.trailing_zeros_64(word)
			b := u8(w * 64 + tz)
			word &= word - 1
			child_idx := t.child_for_byte(node_idx, b)
			if child_idx < 0 {
				continue
			}
			mut next_fsm := *fsm
			if next_fsm.feed_byte(b) {
				mut next_guard := JsonDegenerationGuard{
					cfg:                     guard.cfg
					consecutive_whitespaces: guard.consecutive_whitespaces
					array_lengths:           guard.array_lengths.clone()
					array_caps:              guard.array_caps.clone()
				}
				next_guard.advance_byte(b)
				if !next_fsm.in_string {
					if b == `[` {
						next_guard.enter_array(-1, 0)
					} else if b == `,` && next_guard.array_lengths.len > 0 {
						next_guard.record_array_item() or {
							eprintln('[cognition] warn=json_degen_record_array_item_rejected node=${node_idx} err=${err}')
							continue
						}
					} else if b == `]` && next_guard.array_lengths.len > 0 {
						next_guard.exit_array() or {
							eprintln('[cognition] warn=json_degen_exit_array_rejected node=${node_idx} err=${err}')
							continue
						}
					}
				}
				t.dfs_json_mask(child_idx, &next_fsm, &next_guard, mut mask, mut visited)
			}
		}
	}
}

// compile_json_mask_trie compiles a VocabBitmask for `JsonGrammarFsm` via parser-trie
// `[4]u64` mask intersection DFS, returning `(bitmask, visited_trie_nodes)`.
pub fn (t &TokenizerPrefixTree) compile_json_mask_trie(fsm JsonGrammarFsm) (VocabBitmask, int) {
	mut mask := new_vocab_bitmask(t.vocab_size)
	if t.nodes.len == 0 {
		return mask, 0
	}
	guard := new_json_degeneration_guard(JsonDegenerationGuardConfig{})
	mut visited := TrieVisitCounter{}
	t.dfs_json_mask(0, &fsm, &guard, mut mask, mut visited)
	return mask, visited.count
}

fn (t &TokenizerPrefixTree) dfs_gbnf_mask(node_idx int, g &GbnfGrammar, st GbnfState, mut mask VocabBitmask, mut visited TrieVisitCounter) {
	visited.count++
	for tid in t.node_token_ids(node_idx) {
		mask.set_allowed(int(tid))
	}
	if st.stacks.len == 0 {
		return
	}
	allowed := g.union_first_byte_mask(st)
	inter := t.intersect_byte_mask(node_idx, allowed)
	for w := 0; w < 4; w++ {
		mut word := inter[w]
		for word != 0 {
			tz := bits.trailing_zeros_64(word)
			b := u8(w * 64 + tz)
			word &= word - 1
			child_idx := t.child_for_byte(node_idx, b)
			if child_idx < 0 {
				continue
			}
			if nxt := g.advance_byte(st, b) {
				t.dfs_gbnf_mask(child_idx, g, nxt, mut mask, mut visited)
			}
		}
	}
}

// compile_gbnf_mask_trie compiles a VocabBitmask for a GBNF parser state via parser-trie
// `[4]u64` mask intersection DFS, returning `(bitmask, visited_trie_nodes)`.
pub fn (t &TokenizerPrefixTree) compile_gbnf_mask_trie(g &GbnfGrammar, st GbnfState) (VocabBitmask, int) {
	mut mask := new_vocab_bitmask(t.vocab_size)
	if t.nodes.len == 0 || st.stacks.len == 0 {
		return mask, 0
	}
	mut visited := TrieVisitCounter{}
	t.dfs_gbnf_mask(0, g, st, mut mask, mut visited)
	return mask, visited.count
}

// forced_tokens_from_bytes performs O(L) greedy longest-match tokenization of a forced byte
// sequence by walking the prefix trie from the root without scanning the vocabulary.
pub fn (t &TokenizerPrefixTree) forced_tokens_from_bytes(forced []u8, max_tokens int) []int {
	if forced.len == 0 || t.nodes.len == 0 {
		return []int{}
	}
	limit := if max_tokens > 0 { max_tokens } else { 32 }
	mut tok_ids := []int{}
	mut pos := 0
	for pos < forced.len && tok_ids.len < limit {
		mut cur := 0
		mut best_id := -1
		mut best_len := 0
		for depth := 0; pos + depth < forced.len; depth++ {
			nxt := t.child_for_byte(cur, forced[pos + depth])
			if nxt < 0 {
				break
			}
			cur = nxt
			node := t.nodes[cur]
			if node.token_end > node.token_start {
				best_id = int(t.token_ids[node.token_start])
				best_len = depth + 1
			}
		}
		if best_id < 0 {
			break
		}
		tok_ids << best_id
		pos += best_len
	}
	return tok_ids
}

// forced_tokens_gbnf extracts deterministic forced bytes from a GBNF state and packs them
// into longest-matching vocabulary tokens in O(L) time via the byte prefix trie.
pub fn (t &TokenizerPrefixTree) forced_tokens_gbnf(g &GbnfGrammar, st GbnfState, max_tokens int) []int {
	limit := if max_tokens > 0 { max_tokens } else { 32 }
	forced := g.forced_bytes(st, limit * 16)
	return t.forced_tokens_from_bytes(forced, limit)
}
