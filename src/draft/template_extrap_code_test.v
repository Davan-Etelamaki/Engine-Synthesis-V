module draft

fn make_code_test_vocab(extra []string) (DigitVocabMap, map[string]u32, []string) {
	mut strs := []string{len: 40, init: ''}
	mut s2id := map[string]u32{}
	for d in 0 .. 10 {
		ch := ('0'[0] + u8(d)).ascii_str()
		id := u32(15 + d)
		strs[id] = ch
		s2id[ch] = id
	}
	base := {
		u32(10): '\n'
		u32(11): '-'
		u32(12): '#'
		u32(13): '.'
		u32(14): ' '
		u32(25): ','
		u32(26): ';'
		u32(27): ':'
		u32(28): '{'
		u32(29): '}'
		u32(30): '['
		u32(31): ']'
		u32(32): '('
		u32(33): ')'
		u32(34): '"'
		u32(35): '\''
		u32(36): '='
		u32(37): '|'
		u32(38): '  '
		u32(39): '    '
	}
	for id, s in base {
		strs[id] = s
		s2id[s] = id
	}
	for s in extra {
		if s.len == 0 || s in s2id {
			continue
		}
		id := u32(strs.len)
		strs << s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	return dmap, s2id, strs
}

fn enc_code(parts []string, s2id map[string]u32) []u32 {
	mut out := []u32{}
	for p in parts {
		if id := s2id[p] {
			out << id
		} else {
			for ch in p.bytes() {
				out << s2id[ch.ascii_str()] or { panic('missing char token: ${ch.ascii_str()}') }
			}
		}
	}
	return out
}

fn dec_code(toks []u32, strs []string) string {
	mut out := ''
	for t in toks {
		if int(t) < strs.len {
			out += strs[t]
		}
	}
	return out
}

fn test_code_extrap_json_1d_wildcard_cycling_enum_and_inline() {
	dmap, s2id, strs := make_code_test_vocab([
		'  {', '    "id": ', '    "name": "', '    "status": "', '    "active": ',
		'  },', '",', 'true', 'false', 'ok', 'warn', 'err', 'alpha', 'beta', 'gamma', 'delta',
		'{"id": ', ', "status": "', '", "active": ', '},', ' {', '    "x": ', '    "y": ',
	])
	assert dmap.ready
	te := TemplateExtrapolator{}

	// 1. Multi-line JSON array of objects: 1D incrementing id + cycling status ("ok"|"warn"|"err") + cycling active (true|false).
	statuses := ['ok', 'warn', 'err', 'ok']
	actives := ['true', 'false', 'true', 'false']
	mut cyc_toks := []u32{}
	for i in 0 .. 4 {
		cyc_toks << enc_code(['  {', '\n'], s2id)
		cyc_toks << enc_code(['    "id": ', '${i + 1}', ',', '\n'], s2id)
		cyc_toks << enc_code(['    "status": "', statuses[i], '",', '\n'], s2id)
		cyc_toks << enc_code(['    "active": ', actives[i], '\n'], s2id)
		cyc_toks << enc_code(['  },', '\n'], s2id)
	}
	p_cyc := te.propose(cyc_toks, &dmap, 127)
	assert p_cyc.source == 'template' && p_cyc.has_nonconst_slot && p_cyc.period_len == 5
	dec_cyc := dec_code(p_cyc.draft, strs)
	assert dec_cyc.starts_with('  {\n    "id": 5,\n    "status": "warn",\n    "active": true\n  },\n  {\n    "id": 6,\n    "status": "err",\n    "active": false\n  },\n')

	// 2. Multi-line JSON with varying "name" wildcard + cycling "active" (true|false), plus mid-block bridge across completed wildcard!
	names := ['alpha', 'beta', 'gamma']
	mut wc_toks := []u32{}
	for i in 0 .. 3 {
		wc_toks << enc_code(['  {', '\n'], s2id)
		wc_toks << enc_code(['    "id": ', '${i + 1}', ',', '\n'], s2id)
		wc_toks << enc_code(['    "name": "', names[i], '",', '\n'], s2id)
		wc_toks << enc_code(['    "active": ', actives[i], '\n'], s2id)
		wc_toks << enc_code(['  },', '\n'], s2id)
	}
	p_wc := te.propose(wc_toks, &dmap, 63)
	assert p_wc.source == 'wildcard' && p_wc.has_nonconst_slot && p_wc.period_len == 5
	assert dec_code(p_wc.draft, strs) == '  {\n    "id": 4,\n    "name": "'

	// Bridge after "delta", -> predicts cycling "active": false, closes object, and starts id: 5!
	mut wc_mid := wc_toks.clone()
	wc_mid << enc_code(['  {', '\n', '    "id": ', '4', ',', '\n', '    "name": "', 'delta', '",'], s2id)
	p_mid := te.propose(wc_mid, &dmap, 63)
	assert p_mid.source == 'wildcard' && p_mid.period_len == 5
	assert dec_code(p_mid.draft, strs) == '\n    "active": false\n  },\n  {\n    "id": 5,\n    "name": "'

	// 3. Inline single-line JSON array with cycling status + 2-token BPE split '}' + ','.
	mut in_toks := []u32{}
	for i in 0 .. 4 {
		if i == 0 {
			in_toks << enc_code(['[', '{"id": ', '${i + 1}', ', "status": "', statuses[i], '"', '}', ','], s2id)
		} else {
			in_toks << enc_code([' ', '{"id": ', '${i + 1}', ', "status": "', statuses[i], '"', '}', ','], s2id)
		}
	}
	p_in := te.propose(in_toks, &dmap, 63)
	assert p_in.draft.len >= 4 && p_in.has_nonconst_slot
	assert dec_code(p_in.draft, strs).starts_with(' {"id": 5, "status": "warn"},')

	// 4. 2D grid of multi-line JSON objects (width=2: x in {0, 100}, y in {0, 50, ...}).
	mut grid_toks := []u32{}
	for row in 0 .. 2 {
		for col in 0 .. 2 {
			grid_toks << enc_code(['  {', '\n'], s2id)
			grid_toks << enc_code(['    "x": ', '${col * 100}', ',', '\n'], s2id)
			grid_toks << enc_code(['    "y": ', '${row * 50}', '\n'], s2id)
			grid_toks << enc_code(['  },', '\n'], s2id)
		}
	}
	p_grid := te.propose(grid_toks, &dmap, 127)
	assert p_grid.source == 'template' && p_grid.has_nonconst_slot
	assert dec_code(p_grid.draft, strs).starts_with('  {\n    "x": 0,\n    "y": 100\n  },\n  {\n    "x": 100,\n    "y": 100\n  },\n')
}

fn test_code_extrap_js_ts_csharp_cpp_java() {
	dmap, s2id, strs := make_code_test_vocab([
		'const ', 'item', ' = ', 'label', 'interface ', 'Field', 'string', 'number',
		'public ', 'public', 'int ', 'int', 'Prop', ' { get; set; }', 'case ', 'break;', 'return ',
		'struct ', 'Node', 'int x;', 'int y;', '};', ' => ', 'val', 'Alpha', 'Beta', 'Gamma',
		'Delta', 'one', 'two', 'three', 'foo', 'bar', 'baz', 'void ', 'handle', '() {',
	])
	te := TemplateExtrapolator{}

	// 1. JavaScript: const declarations with varying string wildcard + incrementing id.
	mut js_toks := []u32{}
	js_toks << enc_code(['const ', 'item', '1', ' = ', '"', 'Alpha', '"', ';', '\n'], s2id)
	js_toks << enc_code(['const ', 'item', '2', ' = ', '"', 'Beta', '"', ';', '\n'], s2id)
	p_js := te.propose(js_toks, &dmap, 63)
	assert p_js.source == 'wildcard' && p_js.has_nonconst_slot
	assert dec_code(p_js.draft, strs) == 'const item3 = "'

	// 2. TypeScript: interface fields with cycling type palette (string|number).
	mut ts_toks := []u32{}
	ts_types := ['string', 'number', 'string']
	for i in 0 .. 3 {
		ts_toks << enc_code(['  ', 'Field', '${i + 1}', ':', ' ', ts_types[i], ';', '\n'], s2id)
	}
	p_ts := te.propose(ts_toks, &dmap, 63)
	assert p_ts.source == 'template' && p_ts.has_nonconst_slot
	assert dec_code(p_ts.draft, strs).starts_with('  Field4: number;\n  Field5: string;\n')

	// 3. C#: auto-properties { get; set; } with varying name wildcard + switch/case blocks.
	mut cs_prop := []u32{}
	cs_prop << enc_code(['  ', 'public', ' ', 'int', ' ', 'Alpha', ' { get; set; }', '\n'], s2id)
	cs_prop << enc_code(['  ', 'public', ' ', 'int', ' ', 'Beta', ' { get; set; }', '\n'], s2id)
	p_cs_prop := te.propose(cs_prop, &dmap, 63)
	assert p_cs_prop.source == 'wildcard'
	assert dec_code(p_cs_prop.draft, strs) == '  public int '

	mut cs_sw := []u32{}
	for i in 1 .. 3 {
		cs_sw << enc_code(['  ', 'case ', '${i}', ':', '\n'], s2id)
		cs_sw << enc_code(['    ', 'val', ' = ', '${i * 10}', ';', '\n'], s2id)
		cs_sw << enc_code(['    ', 'break;', '\n'], s2id)
	}
	p_cs_sw := te.propose(cs_sw, &dmap, 63)
	assert p_cs_sw.source == 'template' && p_cs_sw.has_nonconst_slot
	assert dec_code(p_cs_sw.draft, strs).starts_with('  case 3:\n    val = 30;\n    break;\n  case 4:')

	// 4. C/C++: structs delimited by '};' (2-token BPE split '}' + ';') + blank-line separation.
	mut cpp_toks := []u32{}
	for i in 1 .. 3 {
		if i > 1 {
			cpp_toks << enc_code(['\n'], s2id)
		}
		cpp_toks << enc_code(['struct ', 'Node', '${i}', ' ', '{', '\n'], s2id)
		cpp_toks << enc_code(['  ', 'int ', 'val', ' = ', '${i * 100}', ';', '\n'], s2id)
		cpp_toks << enc_code(['}', ';', '\n'], s2id)
	}
	p_cpp := te.propose(cpp_toks, &dmap, 63)
	assert p_cpp.source == 'template' && p_cpp.has_nonconst_slot
	assert dec_code(p_cpp.draft, strs).starts_with('\nstruct Node3 {\n  int val = 300;\n};\n')

	// 5. Java: repeating methods with '}' closing delimiter and mid-block partial.
	mut java_toks := []u32{}
	for i in 1 .. 3 {
		java_toks << enc_code(['  ', 'public ', 'void ', 'handle', '${i}', '() {', '\n'], s2id)
		java_toks << enc_code(['    ', 'val', ' = ', '${i * 5}', ';', '\n'], s2id)
		java_toks << enc_code(['  ', '}', '\n'], s2id)
	}
	java_toks << enc_code(['  ', 'public ', 'void ', 'handle', '3', '() {', '\n'], s2id)
	p_java := te.propose(java_toks, &dmap, 63)
	assert p_java.source == 'template' && p_java.has_nonconst_slot
	assert dec_code(p_java.draft, strs).starts_with('    val = 15;\n  }\n  public void handle4() {\n')
}

fn test_code_extrap_rust_vlang_go() {
	dmap, s2id, strs := make_code_test_vocab([
		' => {', '  },', '  }', 'return ', 'pub fn ', 'fn ', 'mut ', 'struct ', 'enum ',
		':=', '@[', '#[', 'derive(Debug)]', 'Item', 'Node', 'ID: ', 'Name: "', 'Val: ',
		'alpha', 'beta', 'gamma', 'foo', 'bar', 'baz', 'x', 'y', 'i32', 'int', 'string',
	])
	te := TemplateExtrapolator{}

	// 1. Rust match arms: N => { ... },
	mut rs_match := []u32{}
	for i in 1 .. 3 {
		rs_match << enc_code(['  ', '${i}', ' => {', '\n'], s2id)
		rs_match << enc_code(['    ', 'x', ' = ', '${i * 10}', ';', '\n'], s2id)
		rs_match << enc_code(['  },', '\n'], s2id)
	}
	p_rs := te.propose(rs_match, &dmap, 63)
	assert p_rs.source == 'template' && p_rs.has_nonconst_slot
	assert dec_code(p_rs.draft, strs).starts_with('  3 => {\n    x = 30;\n  },\n  4 => {\n')

	// 2. Rust #[derive(Debug)] struct blocks with varying field name wildcard.
	mut rs_st := []u32{}
	rs_names := ['alpha', 'beta']
	for i in 0 .. 2 {
		rs_st << enc_code(['#[', 'derive(Debug)]', '\n'], s2id)
		rs_st << enc_code(['struct ', 'Item', '${i + 1}', ' ', '{', '\n'], s2id)
		rs_st << enc_code(['  ', rs_names[i], ':', ' ', 'i32', ',', '\n'], s2id)
		rs_st << enc_code(['}', '\n'], s2id)
	}
	p_rs_st := te.propose(rs_st, &dmap, 63)
	assert p_rs_st.source == 'wildcard' && p_rs_st.has_nonconst_slot
	assert dec_code(p_rs_st.draft, strs) == '#[derive(Debug)]\nstruct Item3 {\n  '

	// 3. V-lang: pub fn with mut + := + struct + match arms N { ... }.
	mut v_fn := []u32{}
	for i in 1 .. 3 {
		v_fn << enc_code(['pub fn ', 'foo', '${i}', '()', ' ', 'int', ' ', '{', '\n'], s2id)
		v_fn << enc_code(['  ', 'mut ', 'x', ' ', ':=', ' ', '${i * 2}', '\n'], s2id)
		v_fn << enc_code(['  ', 'return ', 'x', '\n'], s2id)
		v_fn << enc_code(['}', '\n'], s2id)
	}
	p_vfn := te.propose(v_fn, &dmap, 63)
	assert p_vfn.source == 'template' && p_vfn.has_nonconst_slot
	assert dec_code(p_vfn.draft, strs).starts_with('pub fn foo3() int {\n  mut x := 6\n  return x\n}\n')

	mut v_match := []u32{}
	for i in 1 .. 3 {
		v_match << enc_code(['  ', '${i}', ' ', '{', '\n'], s2id)
		v_match << enc_code(['    ', 'y', ' = ', '${i * 100}', '\n'], s2id)
		v_match << enc_code(['  }', '\n'], s2id)
	}
	p_vm := te.propose(v_match, &dmap, 63)
	assert p_vm.source == 'template' && p_vm.has_nonconst_slot
	assert dec_code(p_vm.draft, strs).starts_with('  3 {\n    y = 300\n  }\n  4 {\n')

	// 4. Go: struct literals with varying Name wildcard.
	mut go_toks := []u32{}
	for i in 0 .. 2 {
		go_toks << enc_code(['  ', 'Node', '{', '\n'], s2id)
		go_toks << enc_code(['    ', 'ID: ', '${i + 1}', ',', '\n'], s2id)
		go_toks << enc_code(['    ', 'Name: "', rs_names[i], '"', ',', '\n'], s2id)
		go_toks << enc_code(['  },', '\n'], s2id)
	}
	p_go := te.propose(go_toks, &dmap, 63)
	assert p_go.source == 'wildcard' && p_go.has_nonconst_slot
	assert dec_code(p_go.draft, strs) == '  Node{\n    ID: 3,\n    Name: "'
}

fn test_code_extrap_python_yaml_toml() {
	dmap, s2id, strs := make_code_test_vocab([
		'def ', 'handler_', '(x):', 'return ', 'elif', 'cmd', '==', 'run(', 'id: ', 'name: ',
		'active: ', '[[items]]', 'id = ', 'name = "', 'true', 'false', 'alpha', 'beta', 'gamma',
		'delta', '  - ', '    ', '  ', 'x + ', '":', '"id"', '"name"',
	])
	te := TemplateExtrapolator{}

	// 1. Python indentation-scoped def blocks (preserving 4-space indent) + mid-block completion.
	mut py_def := []u32{}
	for i in 1 .. 3 {
		py_def << enc_code(['def ', 'handler_', '${i}', '(x):', '\n'], s2id)
		py_def << enc_code(['    ', 'return ', 'x + ', '${i * 10}', '\n'], s2id)
	}
	p_py := te.propose(py_def, &dmap, 63)
	assert p_py.source == 'template' && p_py.has_nonconst_slot && p_py.period_len == 2
	assert dec_code(p_py.draft, strs).starts_with('def handler_3(x):\n    return x + 30\ndef handler_4(x):\n')

	// Mid-block after emitting def handler_3(x):\n -> completes indented body + handler_4!
	mut py_mid := py_def.clone()
	py_mid << enc_code(['def ', 'handler_', '3', '(x):', '\n'], s2id)
	p_py_mid := te.propose(py_mid, &dmap, 63)
	assert p_py_mid.source == 'template' && p_py_mid.period_len == 2
	assert dec_code(p_py_mid.draft, strs).starts_with('    return x + 30\ndef handler_4(x):\n')

	// 2. Python elif blocks with varying string wildcard + list-of-dicts.
	mut py_elif := []u32{}
	cmds := ['alpha', 'beta']
	for i in 0 .. 2 {
		py_elif << enc_code(['elif', ' ', 'cmd', ' ', '==', ' ', '"', cmds[i], '":', '\n'], s2id)
		py_elif << enc_code(['    ', 'run(', '${i + 1}', ')', '\n'], s2id)
	}
	p_elif := te.propose(py_elif, &dmap, 63)
	assert p_elif.source == 'wildcard' && p_elif.has_nonconst_slot && p_elif.period_len == 2
	assert dec_code(p_elif.draft, strs) == 'elif cmd == "'

	mut py_dicts := []u32{}
	for i in 0 .. 2 {
		py_dicts << enc_code(['    ', '{', '"id"', ':', ' ', '${i + 1}', ',', ' ', '"name"', ':', ' ', '"', cmds[i], '"', '}', ',', '\n'], s2id)
	}
	p_dicts := te.propose(py_dicts, &dmap, 63)
	assert p_dicts.source == 'wildcard' && p_dicts.has_nonconst_slot
	assert dec_code(p_dicts.draft, strs) == '    {"id": 3, "name": "'

	// 3. YAML indentation-scoped list items with cycling boolean + varying name wildcard.
	mut yaml_toks := []u32{}
	y_names := ['alpha', 'beta', 'gamma']
	y_bools := ['true', 'false', 'true']
	for i in 0 .. 3 {
		yaml_toks << enc_code(['  - ', 'id: ', '${i + 1}', '\n'], s2id)
		yaml_toks << enc_code(['    ', 'name: ', y_names[i], '\n'], s2id)
		yaml_toks << enc_code(['    ', 'active: ', y_bools[i], '\n'], s2id)
	}
	p_yaml := te.propose(yaml_toks, &dmap, 63)
	assert p_yaml.source == 'wildcard' && p_yaml.has_nonconst_slot && p_yaml.period_len == 3
	assert dec_code(p_yaml.draft, strs) == '  - id: 4\n    name: '

	// 4. TOML [[items]] flat-header blocks separated by blank lines.
	mut toml_toks := []u32{}
	for i in 0 .. 2 {
		if i > 0 {
			toml_toks << enc_code(['\n'], s2id)
		}
		toml_toks << enc_code(['[[items]]', '\n'], s2id)
		toml_toks << enc_code(['id = ', '${i + 1}', '\n'], s2id)
		toml_toks << enc_code(['name = "', cmds[i], '"', '\n'], s2id)
	}
	p_toml := te.propose(toml_toks, &dmap, 63)
	assert p_toml.source == 'wildcard' && p_toml.has_nonconst_slot && p_toml.period_len == 4
	assert dec_code(p_toml.draft, strs) == '\n[[items]]\nid = 3\nname = "'
}

fn test_code_extrap_sql_protobuf_markdown_and_prose_guards() {
	dmap, s2id, strs := make_code_test_vocab([
		'  (', ', \'', '\', \'', '\'),', 'admin', 'user', 'alice', 'bob', 'carol', 'dave',
		'  string ', 'field_', ' = ', 'alpha', 'beta', 'gamma', 'delta',
		'| ', ' | ', ' |', 'ok', 'warn', 'err', 'true', 'false',
		'The', ' quick', ' brown', ' fox', ' jumps', ' over', ' lazy', ' dog',
		' slow', ' red', ' cat', ' walks', ' under', ' quiet', ' tree',
		'In', ' the', ' morning', ' sun', ' rose', ' wind', ' blew', ' rain', ' fell',
		'Hello', ' she', ' said', 'Goodbye', ' he', ' replied',
	])
	te := TemplateExtrapolator{}

	// 1. SQL VALUES rows: incrementing id + varying name wildcard + cycling role ('admin'|'user').
	mut sql_toks := []u32{}
	users := ['alice', 'bob', 'carol']
	roles := ['admin', 'user', 'admin']
	for i in 0 .. 3 {
		sql_toks << enc_code(['  ', '(', '${i + 1}', ',', ' ', '\'', users[i], '\', \'', roles[i], '\'),', '\n'], s2id)
	}
	p_sql := te.propose(sql_toks, &dmap, 63)
	assert p_sql.source == 'wildcard' && p_sql.has_nonconst_slot
	assert dec_code(p_sql.draft, strs) == '  (4, \''

	// Bridge across 'dave', -> emits cycling role 'user' and starts row 5!
	mut sql_mid := sql_toks.clone()
	sql_mid << enc_code(['  ', '(', '4', ',', ' ', '\'', 'dave', '\', \''], s2id)
	p_sql_mid := te.propose(sql_mid, &dmap, 63)
	assert p_sql_mid.source == 'wildcard'
	assert dec_code(p_sql_mid.draft, strs) == 'user\'),\n  (5, \''

	// 2. Protobuf fields: deterministic AND varying field name wildcard + bridge.
	mut pb_det := []u32{}
	for i in 1 .. 4 {
		pb_det << enc_code(['  string ', 'field_', '${i}', ' = ', '${i}', ';', '\n'], s2id)
	}
	p_pb_det := te.propose(pb_det, &dmap, 63)
	assert p_pb_det.source == 'template' && p_pb_det.has_nonconst_slot
	assert dec_code(p_pb_det.draft, strs).starts_with('  string field_4 = 4;\n  string field_5 = 5;\n')

	mut pb_wc := []u32{}
	pb_names := ['alpha', 'beta', 'gamma']
	for i in 0 .. 3 {
		pb_wc << enc_code(['  string ', pb_names[i], ' = ', '${i + 1}', ';', '\n'], s2id)
	}
	mut pb_mid := pb_wc.clone()
	pb_mid << enc_code(['  string ', 'delta', ' = '], s2id)
	p_pb_mid := te.propose(pb_mid, &dmap, 63)
	assert p_pb_mid.source == 'wildcard' && p_pb_mid.has_nonconst_slot
	assert dec_code(p_pb_mid.draft, strs) == '4;\n  string '

	// 3. Markdown table rows: | 1 | alpha | ok | with cycling status + bridge.
	mut md_toks := []u32{}
	md_st := ['ok', 'warn', 'err', 'ok']
	md_nm := ['alpha', 'beta', 'gamma', 'delta']
	for i in 0 .. 4 {
		md_toks << enc_code(['|', ' ', '${i + 1}', ' ', '|', ' ', md_nm[i], ' ', '|', ' ', md_st[i], ' ', '|', '\n'], s2id)
	}
	p_md := te.propose(md_toks, &dmap, 63)
	assert p_md.source == 'wildcard' && p_md.has_nonconst_slot
	assert dec_code(p_md.draft, strs) == '| 5 | '
	mut md_mid := md_toks.clone()
	md_mid << enc_code(['|', ' ', '5', ' ', '|', ' ', 'alice', ' ', '|'], s2id)
	p_md_mid := te.propose(md_mid, &dmap, 63)
	assert p_md_mid.source == 'wildcard'
	assert dec_code(p_md_mid.draft, strs) == ' warn |\n| 6 | '

	// 4. Negative prose controls: plain English prose & dialogue must NEVER trigger code extrapolation.
	prose1 := enc_code([
		'The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the', ' lazy', ' dog', '.', '\n',
		'The', ' slow', ' red', ' cat', ' walks', ' under', ' the', ' quiet', ' tree', '.', '\n',
	], s2id)
	assert te.propose(prose1, &dmap, 63).draft.len == 0

	prose2 := enc_code([
		'In', ' the', ' morning', ' the', ' sun', ' rose', '.', '\n',
		'In', ' the', ' morning', ' the', ' wind', ' blew', '.', '\n',
		'In', ' the', ' morning', ' the', ' rain', ' fell', '.', '\n',
	], s2id)
	lines_p2, partial_p2 := split_trailing_lines(prose2, &dmap)
	assert evaluate_code_blocks(prose2, lines_p2, partial_p2, &dmap, 63).draft.len == 0

	dialogue := enc_code([
		'"', 'Hello', ',', '"', ' she', ' said', '.', '\n',
		'"', 'Goodbye', ',', '"', ' he', ' replied', '.', '\n',
	], s2id)
	lines_dlg, partial_dlg := split_trailing_lines(dialogue, &dmap)
	assert evaluate_code_blocks(dialogue, lines_dlg, partial_dlg, &dmap, 63).draft.len == 0
	assert te.propose(dialogue, &dmap, 63).draft.len == 0
}

fn test_code_extrap_creative_svg_and_html_structural_bridges() {
	dmap, s2id, strs := make_code_test_vocab([
		'   ', '     ', ' <', ' </', 'linear', 'Gradient', ' id', '="', 'b', 'ld', 'A', 'B', 'C',
		' x', ' y', '">', '>', 'stop', ' offset', '%"', ' stop', '-color', '="#', '"/>', '"/><',
		'a', 'c', 'd', 'e', 'f', 'rect', ' width', ' height', ' fill',
		' --', 'bg', 'surface', 'text', 'accent', ' #', 'ffffff', 'fa', 'ef',
	])
	te := TemplateExtrapolator{}

	// 1. Multi-line <linearGradient> blocks with Qwen-BPE '="#' hex colors & generic </linearGradient> closing tag.
	mut grad := []u32{}
	ids := ['A', 'B']
	c0 := ['1a2340', '241a45']
	c1 := ['0e1530', '150f30']
	c2 := ['070b1d', '0a0720']
	for i in 0 .. 2 {
		grad << enc_code(['   ', ' <', 'linear', 'Gradient', ' id', '="', 'b', 'ld', ids[i], '"',
			' x', '1', '="', '0', '"', ' y', '1', '="', '0', '"', ' x', '2', '="', '1', '"',
			' y', '2', '="', '0', '">', '\n'], s2id)
		grad << enc_code(['     ', ' <', 'stop', ' offset', '="', '0', '%"', ' stop', '-color',
			'="#', c0[i], '"/><', 'stop', ' offset', '="', '60', '%"', ' stop', '-color', '="#',
			c1[i], '"/><', 'stop', ' offset', '="', '100', '%"', ' stop', '-color', '="#',
			c2[i], '"/>', '\n'], s2id)
		grad << enc_code(['   ', ' </', 'linear', 'Gradient', '>', '\n'], s2id)
	}
	p_g0 := te.propose(grad, &dmap, 127)
	assert p_g0.source == 'wildcard' && p_g0.period_len == 3
	assert dec_code(p_g0.draft, strs) == '    <linearGradient id="bld'

	mut grad_mid1 := grad.clone()
	grad_mid1 << enc_code(['   ', ' <', 'linear', 'Gradient', ' id', '="', 'b', 'ld', 'C', '"'], s2id)
	p_g1 := te.propose(grad_mid1, &dmap, 127)
	assert p_g1.source == 'wildcard'
	assert dec_code(p_g1.draft, strs) == ' x1="0" y1="0" x2="1" y2="0">\n      <stop offset="0%" stop-color="#'

	mut grad_mid2 := grad_mid1.clone()
	grad_mid2 << enc_code([' x', '1', '="', '0', '"', ' y', '1', '="', '0', '"', ' x', '2', '="',
		'1', '"', ' y', '2', '="', '0', '">', '\n', '     ', ' <', 'stop', ' offset', '="', '0',
		'%"', ' stop', '-color', '="#', '123048', '"/><'], s2id)
	p_g2 := te.propose(grad_mid2, &dmap, 127)
	assert p_g2.source == 'wildcard'
	assert dec_code(p_g2.draft, strs) == 'stop offset="60%" stop-color="#'

	// 2. Non-linear <stop offset="..."> with varying '="#' hex colors: stops cleanly and bridges structurally.
	mut stops := []u32{}
	offs := ['0', '45', '80']
	scols := ['050518', '121240', '2b1a55']
	for i in 0 .. 3 {
		stops << enc_code(['     ', ' <', 'stop', ' offset', '="', offs[i], '%"', ' stop',
			'-color', '="#', scols[i], '"/>', '\n'], s2id)
	}
	p_s0 := te.propose(stops, &dmap, 63)
	assert p_s0.source in ['template', 'wildcard']
	assert dec_code(p_s0.draft, strs) == '      <stop offset="'

	mut stops_end := stops.clone()
	stops_end << enc_code(['     ', ' <', 'stop', ' offset', '="', '100', '%"', ' stop',
		'-color', '="#', '4a2568', '"/>'], s2id)
	p_s1 := te.propose(stops_end, &dmap, 63)
	assert p_s1.source == 'wildcard'
	assert dec_code(p_s1.draft, strs) == '\n      <stop offset="'

	// 3. Creative SVG <rect> with unpredictable x, y, fill="#..." bridges constant width/height/fill skeleton.
	mut rects := []u32{}
	rxs := ['40', '115', '205', '270']
	rys := ['210', '160', '240', '190']
	rcols := ['1a2340', '241a45', '123048', '0e1530']
	for i in 0 .. 4 {
		rects << enc_code(['   ', ' <', 'rect', ' x', '="', rxs[i], '"', ' y', '="', rys[i], '"',
			' width', '="', '90', '"', ' height', '="', '90', '"', ' fill', '="#', rcols[i],
			'"/>', '\n'], s2id)
	}
	mut rects_mid := rects.clone()
	rects_mid << enc_code(['   ', ' <', 'rect', ' x', '="', '365', '"', ' y', '="', '180', '"'], s2id)
	p_rm := te.propose(rects_mid, &dmap, 63)
	assert p_rm.source == 'wildcard'
	assert dec_code(p_rm.draft, strs) == ' width="90" height="90" fill="#'

	// 4. CSS custom properties with Qwen-BPE ' #' hex opener bridge across hex values into next '--'.
	mut css := []u32{}
	css << enc_code(['   ', ' --', 'bg', ':', ' #', 'f4f6', 'fa', ';', '\n'], s2id)
	css << enc_code(['   ', ' --', 'surface', ':', ' #', 'ffffff', ';', '\n'], s2id)
	css << enc_code(['   ', ' --', 'text', ':', ' #', '1e2433', ';', '\n'], s2id)
	mut css_mid := css.clone()
	css_mid << enc_code(['   ', ' --', 'accent', ':', ' #', '4f6df5'], s2id)
	p_css := te.propose(css_mid, &dmap, 63)
	assert p_css.draft.len == 0 // stops until ';' confirms hex end
	css_mid << enc_code([';'], s2id)
	p_css2 := te.propose(css_mid, &dmap, 63)
	// After ';', bridges '\n    --' (3 tokens < 4 min_out, so safe no-op; verify no garbage).
	assert p_css2.draft.len == 0 || dec_code(p_css2.draft, strs) == '\n    --'
}

fn test_code_extrap_level3_creative_svg_and_html_app_traces() {
	dmap, s2id, strs := make_code_test_vocab([
		'   ', '     ', ' <', '<', 'linear', 'radial', 'Gradient', ' id', '="', 'sky', 'moon',
		'Grad', 'bld', 'A', 'B', 'C', '"', ' x', ' y', ' cx', ' cy', ' r', '>', '>\n', 'stop',
		' offset', '%', ' stop', '-color', '="#', '"/>\n', ' </', '</', '/', 'a', 'b', 'c', 'd', 'e', 'f',
		':root', ' {\n', ' --', 'bg', 'surface', '-2', 'text', '-muted', 'border', 'primary',
		'-hover', 'danger', ':', ' #', ';\n', '}\n', '[data-theme="dark"]', 'The', ' quick',
		' brown', ' fox', ' --', ' note:', ' value', ' <', ' x', ' = ',
	])
	te := TemplateExtrapolator{}

	// 1. Creative SVG trace (svg_chat_think): non-adjacent <stop> and <linearGradient> bridges
	// with Qwen3 fused '"/>\n' and '>\n' tokens.
	mut svg := []u32{}
	svg << enc_code(['   ', ' <', 'linear', 'Gradient', ' id', '="', 'sky', '"', ' x', '1', '="',
		'0', '"', ' y', '1', '="', '0', '"', ' x', '2', '="', '0', '"', ' y', '2', '="', '1', '"',
		'>\n'], s2id)
	svg << enc_code(['     ', ' <', 'stop', ' offset', '="', '0', '%', '"', ' stop', '-color', '="#',
		'05071c', '"/>\n'], s2id)
	svg << enc_code(['     ', ' <', 'stop', ' offset', '="', '45', '%', '"', ' stop', '-color', '="#',
		'141a45', '"/>\n'], s2id)
	svg << enc_code(['     ', ' <', 'stop', ' offset', '="', '100', '%', '"', ' stop', '-color', '="#',
		'6b3f7a', '"/>\n'], s2id)
	svg << enc_code(['   ', ' </', 'linear', 'Gradient', '>\n'], s2id)
	// First <stop> inside a new <radialGradient> block (non-adjacent to prior <stop> lines!):
	svg << enc_code(['   ', ' <', 'radial', 'Gradient', ' id', '="', 'moon', 'Grad', '"', ' cx',
		'="', '40', '%', '"', ' cy', '="', '35', '%', '"', ' r', '="', '75', '%', '"', '>\n'], s2id)
	mut svg_stop_part := svg.clone()
	svg_stop_part << enc_code(['     ', ' <', 'stop', ' offset', '="', '70', '%'], s2id)
	p_nonadj := te.propose(svg_stop_part, &dmap, 63)
	assert p_nonadj.source == 'wildcard'
	assert dec_code(p_nonadj.draft, strs) == '" stop-color="#'

	// Non-adjacent <linearGradient> blocks (bldA, bldB -> bldC bridges x1/y1/x2/y2 + first <stop>!).
	for id_s in ['A', 'B'] {
		svg << enc_code(['   ', ' <', 'linear', 'Gradient', ' id', '="', 'bld', id_s, '"', ' x',
			'1', '="', '0', '"', ' y', '1', '="', '0', '"', ' x', '2', '="', '1', '"', ' y', '2',
			'="', '0', '"', '>\n'], s2id)
		svg << enc_code(['     ', ' <', 'stop', ' offset', '="', '0', '%', '"', ' stop', '-color',
			'="#', '1a2140', '"/>\n'], s2id)
		svg << enc_code(['     ', ' <', 'stop', ' offset', '="', '60', '%', '"', ' stop', '-color',
			'="#', '10152e', '"/>\n'], s2id)
		svg << enc_code(['     ', ' <', 'stop', ' offset', '="', '100', '%', '"', ' stop', '-color',
			'="#', '0a0e22', '"/>\n'], s2id)
		svg << enc_code(['   ', ' </', 'linear', 'Gradient', '>\n'], s2id)
	}
	mut svg_bldc := svg.clone()
	svg_bldc << enc_code(['   ', ' <', 'linear', 'Gradient', ' id', '="', 'bld', 'C', '"'], s2id)
	p_bldc := te.propose(svg_bldc, &dmap, 127)
	assert p_bldc.source == 'wildcard'
	assert dec_code(p_bldc.draft, strs).starts_with(' x1="0" y1="0" x2="1" y2="0">\n      <stop offset="0%" stop-color="#')

	// 2. HTML app CSS theme mirror (html_app_think): [data-theme="dark"] mirrors :root custom properties.
	mut css := []u32{}
	css << enc_code([':root', ' {\n'], s2id)
	root_props := [
		['bg', 'f4f6fa'],
		['surface', 'ffffff'],
		['surface', '-2', 'eef1f6'],
		['text', '1e2430'],
		['text', '-muted', '6b7686'],
		['border', 'dde3ec'],
		['primary', '4f6df5'],
		['primary', '-hover', '3d5ae8'],
		['danger', 'e5484d'],
	]
	for rp in root_props {
		mut line := ['   ', ' --']
		for k in 0 .. rp.len - 1 {
			line << rp[k]
		}
		line << [':', ' #', rp[rp.len - 1], ';\n']
		css << enc_code(line, s2id)
	}
	css << enc_code(['}\n', '[data-theme="dark"]', ' {\n'], s2id)
	dark_props := [
		['bg', '12151c'],
		['surface', '1c212c'],
		['surface', '-2', '252b38'],
		['text', 'e8ebf2'],
		['text', '-muted', '8b95a7'],
		['border', '2e3544'],
		['primary', '6c85ff'],
		['primary', '-hover', '5a75f2'],
		['danger', 'ff6369'],
	]
	for i in 0 .. 2 {
		dp := dark_props[i]
		css << enc_code(['   ', ' --', dp[0], ':', ' #', dp[1], ';\n'], s2id)
	}
	// After 2 matching properties (--bg, --surface), mirrors all 7 remaining properties sequentially!
	mut css_acc := 0
	for i in 2 .. dark_props.len {
		dp := dark_props[i]
		p_mirror := te.propose(css, &dmap, 63)
		assert p_mirror.source == 'wildcard' && p_mirror.draft.len >= 4
		mut expected_line := ['   ', ' --']
		for k in 0 .. dp.len - 1 {
			expected_line << dp[k]
		}
		expected_line << [':', ' #', dp[dp.len - 1], ';\n']
		exp_toks := enc_code(expected_line, s2id)
		assert exp_toks.len > p_mirror.draft.len
		assert exp_toks[..p_mirror.draft.len] == p_mirror.draft
		css_acc += p_mirror.draft.len
		css << exp_toks
	}
	assert css_acc >= 35

	// 3. Anti-prose guard: distinct English prose lines with '--' or ':' must produce zero proposals.
	prose := enc_code(['The', ' quick', ' brown', ' fox', ' --', ' note:', ' value', '\n', 'The',
		' fox', ' --', ' note:', ' x', '\n', 'The', ' quick'], s2id)
	assert te.propose(prose, &dmap, 63).draft.len == 0
}

fn test_code_extrap_fresh_json_objects_fused_nl_cycling_replay() {
	dmap, s2id, strs := make_code_test_vocab([
		'[\n', '{"', 'id', '":', ' "', 'code', 'ITEM', '",', 'score', 'active', ' true', ' false',
		'tier', 'ok', 'warn', 'err', '"},\n',
	])
	assert dmap.ready && dmap.ends_with_nl[s2id['"},\n']]

	tiers := ['ok', 'warn', 'err']
	encode_row := fn [s2id, tiers] (id_val int, score_val int, idx int) []u32 {
		act := if idx % 2 == 0 { ' true' } else { ' false' }
		tier := tiers[idx % 3]
		return enc_code(['{"', 'id', '":', ' ', '${id_val}', ',', ' "', 'code', '":', ' "', 'ITEM',
			'-', '${id_val}', '",', ' "', 'score', '":', ' ', '${score_val}', ',', ' "', 'active',
			'":', act, ',', ' "', 'tier', '":', ' "', tier, '"},\n'], s2id)
	}

	mut full := enc_code(['[\n'], s2id)
	for i in 0 .. 56 {
		// Exact trace from fresh_json_objects.txt including line 31 model typo (id=28 at i=29).
		id_val := if i == 29 { 28 } else if i >= 30 { i } else { i + 1 }
		score_val := 100 + i * 5
		full << encode_row(id_val, score_val, i)
	}

	mut te := TemplateExtrapolator{}
	mut sam := new_replay_sam(8192)
	mut pos := enc_code(['[\n'], s2id).len + encode_row(1, 100, 0).len + encode_row(2, 105, 1).len
	sam.ingest(full[..pos])
	mut hit_log := []string{}
	for pos < full.len {
		rem := full.len - pos
		mtp_len := if rem < 15 { rem } else { 15 }
		mtp_cand := full[pos..pos + mtp_len].clone()
		sm := sam.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te.try_propose_over_replay(full[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < full.len && tpl_draft[acc] == full[pos + acc] {
				acc++
			}
			hit_log << 'pos=${pos} prop=${tpl_draft.len} acc=${acc}'
			te.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= full.len { acc + 1 } else { full.len - pos }
			for k in 0 .. step {
				sam.extend(full[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= full.len { mtp_len } else { full.len - pos }
			for k in 0 .. step {
				sam.extend(full[pos + k])
			}
			pos += step
		}
	}
	e_acc := if te.hits > 0 { f64(te.total_accepted) / f64(te.hits) } else { 0.0 }
	_ = strs
	_ = hit_log
	assert te.hits >= 4 && te.hits <= 10
	assert e_acc > 150.0
	assert te.total_accepted > u64(full.len * 8 / 10)
}

fn test_code_extrap_fresh_python_defs_fused_ws_replay() {
	dmap, s2id, strs := make_code_test_vocab([
		'RECORDS', ' =', ' [\n', '    ', "{'", 'id', "': ", "':", ', ', "'x", "'y", "'tag", "'row_",
		"'},\n", ']\n\n', 'def', ' handler_', '(x:', ' int)', ' ->', ' int:\n', 'return', ' x',
		' +', '\n\n',
	])
	assert dmap.ready && dmap.ends_with_nl[s2id["'},\n"]] && dmap.ends_with_nl[s2id['\n\n']]
	assert tokens_equiv_horiz_ws(s2id["': "], s2id["':"], &dmap)

	encode_rec := fn [s2id] (idx int, missing_y_space bool) []u32 {
		y_sep := if missing_y_space { "':" } else { "': " }
		return enc_code(['    ', "{'", 'id', "': ", '${idx}', ', ', "'x", "': ", '${idx * 10}',
			', ', "'y", y_sep, '${15 + idx * 5}', ', ', "'tag", "': ", "'row_", '${idx}',
			"'},\n"], s2id)
	}
	encode_def := fn [s2id] (idx int) []u32 {
		return enc_code(['def', ' handler_', '${idx}', '(x:', ' int)', ' ->', ' int:\n', '    ',
			'return', ' x', ' +', ' ', '1', '\n\n'], s2id)
	}

	// Direct check right after line 14 ('y':85): must match prior skeleton and emit clean 'y': 90.
	mut prefix14 := enc_code(['RECORDS', ' =', ' [\n'], s2id)
	for idx in 1 .. 15 {
		prefix14 << encode_rec(idx, idx == 14)
	}
	te_chk := TemplateExtrapolator{}
	p15 := te_chk.propose(prefix14, &dmap, 511)
	assert p15.source == 'template' && p15.draft.len == 511
	dec15 := dec_code(p15.draft, strs)
	assert dec15.starts_with("    {'id': 15, 'x': 150, 'y': 90, 'tag': 'row_15'},\n")
	assert !dec15.contains("'y':90")

	// Full replay of RECORDS (1..50, with line 14 'y':85) + 20 def handler_N blocks.
	mut full := enc_code(['RECORDS', ' =', ' [\n'], s2id)
	for idx in 1 .. 51 {
		full << encode_rec(idx, idx == 14)
	}
	full << enc_code([']\n\n'], s2id)
	for idx in 1 .. 21 {
		full << encode_def(idx)
	}

	mut te := TemplateExtrapolator{}
	mut sam := new_replay_sam(8192)
	mut pos := enc_code(['RECORDS', ' =', ' [\n'], s2id).len + encode_rec(1, false).len +
		encode_rec(2, false).len
	sam.ingest(full[..pos])
	for pos < full.len {
		rem := full.len - pos
		mtp_len := if rem < 15 { rem } else { 15 }
		mtp_cand := full[pos..pos + mtp_len].clone()
		sm := sam.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te.try_propose_over_replay(full[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < full.len && tpl_draft[acc] == full[pos + acc] {
				acc++
			}
			te.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= full.len { acc + 1 } else { full.len - pos }
			for k in 0 .. step {
				sam.extend(full[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= full.len { mtp_len } else { full.len - pos }
			for k in 0 .. step {
				sam.extend(full[pos + k])
			}
			pos += step
		}
	}
	e_acc := if te.hits > 0 { f64(te.total_accepted) / f64(te.hits) } else { 0.0 }
	assert te.hits >= 4 && te.hits <= 9
	assert e_acc > 170.0
	assert te.total_accepted > u64(full.len * 8 / 10)
}

fn test_code_extrap_creative_inline_tags_single_prior_and_css_lcp() {
	dmap, s2id, strs := make_code_test_vocab([
		'   ', '     ', ' <', '<', 'stop', ' offset', '="', '%', '"', ' stop', '-color', '="#',
		'"/>', '"/>\n', 'pattern', ' id', 'win', 'Warm', 'Cool', ' width', ' height', ' pattern',
		'Units', 'userSpaceOnUse', '>\n', 'display', ':', ' flex', ';', ' align', '-items',
		' center', ' gap', 'px', ';\n', 'border', ' solid', ' var', '(--', 'border', ')', ';\n',
		'background', 'surface', '-2', ' The', ' quick', ' brown', ' fox', 'note:', ' value',
		'item', 'a', 'b', 'c', 'd', 'e', 'f',
	])
	te := TemplateExtrapolator{}

	// 1. Inline self-closing SVG <stop .../><stop .../> tags on a single line (svg_chat_think line 28).
	mut inline_stops := enc_code([
		'     ', ' <', 'stop', ' offset', '="', '0', '%', '"', ' stop', '-color', '="#', '1a1f3d',
		'"/>', '<', 'stop', ' offset', '="', '55', '%', '"', ' stop', '-color', '="#', '12152e',
		'"/>', '<', 'stop', ' offset', '="', '100', '%',
	], s2id)
	p_inl := te.propose(inline_stops, &dmap, 63)
	assert p_inl.source == 'wildcard'
	assert dec_code(p_inl.draft, strs) == '" stop-color="#'

	// 2. Single-prior XML tag bridge (<pattern id="winWarm" ...> -> <pattern id="winCool" ...>).
	mut pat := enc_code([
		'   ', ' <', 'pattern', ' id', '="', 'win', 'Warm', '"', ' width', '="', '14', '"',
		' height', '="', '18', '"', ' pattern', 'Units', '="', 'userSpaceOnUse', '>\n',
		'   ', ' <', 'pattern', ' id', '="', 'win', 'Cool', '"', ' width', '="', '12', '"',
		' height', '="', '16',
	], s2id)
	p_pat := te.propose(pat, &dmap, 63)
	assert p_pat.source == 'wildcard'
	assert dec_code(p_pat.draft, strs) == '" patternUnits="'

	// 3. CSS declaration LCP recall (html_app_think: non-adjacent display: flex and border: 1px solid var(--border);).
	mut css := enc_code([
		'    ', 'display', ':', ' flex', ';', ' align', '-items', ':', ' center', ';', ' gap', ':',
		' ', '12', 'px', ';\n',
		'    ', 'border', ':', ' ', '1', 'px', ' solid', ' var', '(--', 'border', ')', ';\n',
		'    ', 'background', ':', ' var', '(--', 'surface', ')', ';\n',
		'    ', 'display', ':', ' flex', ';', ' align', '-items', ':', ' center', ';', ' gap', ':',
		' ', '6', 'px', ';\n',
		'    ', 'border', ':', ' ', '1', 'px', ' solid', ' var', '(--', 'border', ')', ';\n',
		'    ', 'display', ':',
	], s2id)
	p_flex := te.propose(css, &dmap, 63)
	assert p_flex.source == 'wildcard'
	assert dec_code(p_flex.draft, strs) == ' flex; align-items: center; gap: '

	mut css_b := css[..css.len - 3].clone()
	css_b << enc_code(['    ', 'border', ':'], s2id)
	p_border := te.propose(css_b, &dmap, 63)
	assert p_border.source == 'wildcard'
	assert dec_code(p_border.draft, strs) == ' 1px solid var(--border);\n'

	// 4. Anti-prose guard: indented prose lines with ':' but no code terminator must produce 0 proposals.
	prose := enc_code([
		'    ', 'note:', ' The', ' quick', ' brown', ' fox', '\n',
		'    ', 'note:', ' The', ' quick', ' brown', ' value', '\n',
		'    ', 'note:',
	], s2id)
	assert te.propose(prose, &dmap, 63).draft.len == 0
}

fn test_code_extrap_creative_svg_stops_css_skip_mirror_and_guards() {
	dmap, s2id, strs := make_code_test_vocab([
		'     ', '   ', ' <', '<', 'stop', ' offset', '="', '%', '"', ' stop', '-color', '="#',
		'-opacity', ' />', '/>\n', '"/><', '"/>', ' --', 'primary', '-hover', 'danger', 'shadow',
		'-lg', ':', ' ', ';', ';\n', ' #', 'rgba', '(', ')', 'px', 'def', 'foo', ' foo', 'bar', ' bar', 'return',
		'{"', '":', '"}', 'The', ' quick', ' brown', ' fox', ' jumps', 'a', 'b', 'c', 'd', 'e', 'f',
	])
	te := TemplateExtrapolator{}

	// 1. Multi-line <stop> tags: adjacent <stop> lines with different trailing attributes still
	// predict the shared '<stop offset="' line-start prefix, and mid-line after stop-color="#..."
	// falls back to the latest <stop> to bridge '" stop-opacity="'.
	mut stops_mixed := enc_code([
		'     ', ' <', 'stop', ' offset', '="', '0', '%', '"', ' stop', '-color', '="#', '050514',
		'"', ' />', '\n',
		'     ', ' <', 'stop', ' offset', '="', '30', '%', '"', ' stop', '-color', '="#', 'ffefb2',
		'"', ' stop', '-opacity', '="', '0', '.', '8', '"', ' />', '\n',
	], s2id)
	p_start := te.propose(stops_mixed, &dmap, 63)
	assert p_start.source == 'wildcard' && dec_code(p_start.draft, strs).starts_with('      <stop offset="')

	// Mid-line after stop-color="#d99a42" following <stop> lines with mixed int/float stop-opacity
	// and earlier <stop> lines without stop-opacity: falls back to latest <stop> and bridges '" stop-opacity="'.
	mut stops_op := stops_mixed.clone()
	stops_op << enc_code([
		'     ', ' <', 'stop', ' offset', '="', '0', '%', '"', ' stop', '-color', '="#', 'ffffff',
		'"', ' stop', '-opacity', '="', '1', '"', ' />', '\n',
		'     ', ' <', 'stop', ' offset', '="', '70', '%', '"', ' stop', '-color', '="#', 'd99a42',
	], s2id)
	p_op := te.propose(stops_op, &dmap, 63)
	assert p_op.source == 'wildcard' && dec_code(p_op.draft, strs) == '" stop-opacity="'

	// 2. Inline fused '"/><' <stop> tags on one line.
	inl_fused := enc_code([
		'     ', ' <', 'stop', ' offset', '="', '0', '%', '"', ' stop', '-color', '="#', '1a1f3d',
		'"/><', 'stop', ' offset', '="', '55', '%', '"', ' stop', '-color', '="#', '12152e',
		'"/><', 'stop', ' offset', '="', '100', '%',
	], s2id)
	p_fused := te.propose(inl_fused, &dmap, 63)
	assert p_fused.source == 'wildcard' && dec_code(p_fused.draft, strs) == '" stop-color="#'

	// 3. CSS custom property mirror recovers after skipping --danger between --primary-hover and --shadow.
	css_skip := enc_code([
		'   ', ' --', 'primary', ':', ' #', '4f6df5', ';\n',
		'   ', ' --', 'primary', '-hover', ':', ' #', '3d5ae8', ';\n',
		'   ', ' --', 'danger', ':', ' #', 'e5484d', ';\n',
		'   ', ' --', 'shadow', ':', ' ', '0', ' ', '1', 'px', ';\n',
		'   ', ' --', 'shadow', '-lg', ':', ' ', '0', ' ', '10', 'px', ';\n',
		'   ', ' --', 'primary', ':', ' #', '6c86ff', ';\n',
		'   ', ' --', 'primary', '-hover', ':', ' #', '5a76f2', ';\n',
		'   ', ' --', 'shadow', ':', ' ', '0', ' ', '1', 'px', ';\n',
	], s2id)
	p_css := te.propose(css_skip, &dmap, 63)
	assert p_css.source == 'wildcard' && dec_code(p_css.draft, strs) == '    --shadow-lg: '

	// 4. Zero false positives on prose, JSON, and Python.
	prose_t := enc_code([
		'The', ' quick', ' brown', ' fox', ' jumps', '\n',
		'The', ' quick', ' fox', ' jumps', '\n',
	], s2id)
	assert te.propose(prose_t, &dmap, 63).draft.len == 0

	json_t := enc_code([
		'{"', 'foo', '":', ' ', '1', '}', '\n',
		'{"', 'bar', '":', ' ', '2', '}', '\n',
	], s2id)
	assert te.propose(json_t, &dmap, 63).draft.len == 0

	py_t := enc_code([
		'def', ' foo', '(', ')', ':', '\n',
		'   ', ' ', 'return', ' ', '1', '\n',
		'def', ' bar', '(', ')', ':', '\n',
	], s2id)
	assert te.propose(py_t, &dmap, 63).draft.len == 0
}

fn test_code_extrap_r17_fresh_v_structs_ws_typos_and_hits() {
	mut strs := []string{len: 256, init: ''}
	mut s2id := map[string]u32{}
	for d in 0 .. 10 {
		ch := ('0'[0] + u8(d)).ascii_str()
		id := u32(15 + d)
		strs[id] = ch
		s2id[ch] = id
	}
	fixed := {
		u32(10): '\n'
		u32(11): '-'
		u32(12): '#'
		u32(13): ' '
		u32(14): '\t'
		u32(30): 'const'
		u32(31): ' entries'
		u32(32): ' ='
		u32(33): ' [\n'
		u32(34): 'Entry'
		u32(35): '{'
		u32(36): ' id'
		u32(37): ':'
		u32(38): ','
		u32(39): ' port'
		u32(40): ' weight'
		u32(41): 'weight'
		u32(42): ' },\n'
		u32(43): ']\n'
		u32(44): 'pub'
		u32(45): ' fn'
		u32(46): ' route'
		u32(47): '('
		u32(48): 'id'
		u32(49): ' int'
		u32(50): ')'
		u32(51): ' string'
		u32(52): ' {\n'
		u32(53): '\treturn'
		u32(54): ' match'
		u32(55): '\t\t'
		u32(56): ' {'
		u32(57): " '"
		u32(58): 'node'
		u32(59): '_'
		u32(60): "' }\n"
		u32(61): 'else'
		u32(62): 'none'
		u32(63): '\t}\n'
		u32(64): '}\n'
	}
	for id, s in fixed {
		strs[id] = s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	assert dmap.ready

	encode_entry := fn [s2id] (idx int, miss_w_sp bool, extra_p_sp bool) []u32 {
		mut parts := ['\t', 'Entry', '{', ' id', ':', ' ', '${idx}', ',']
		if extra_p_sp {
			parts << ' '
		}
		parts << [' port', ':', ' ', '${8000 + idx}', ',']
		parts << if miss_w_sp { 'weight' } else { ' weight' }
		parts << [':', ' ', '${5 + 5 * idx}', ' },\n']
		return enc_code(parts, s2id)
	}
	encode_arm := fn [s2id] (idx int, dbl_sp bool) []u32 {
		mut parts := ['\t\t', '${idx}', ' {', " '"]
		if dbl_sp {
			parts << [' ', ' ']
		}
		parts << ['node', '_', '${idx}', "' }\n"]
		return enc_code(parts, s2id)
	}

	// Build exact R17 fresh_v_structs sample (line 41 missing space, lines 42..46 extra space, line 74 two spaces).
	mut full := enc_code(['const', ' entries', ' =', ' [\n'], s2id)
	for idx in 1 .. 46 {
		full << encode_entry(idx, idx == 40, idx >= 41)
	}
	entry_41_end := full.len - encode_entry(42, false, true).len * 4
	full << enc_code([']\n', '\n', 'pub', ' fn', ' route', '(', 'id', ' int', ')', ' string', ' {\n',
		'\treturn', ' match', ' id', ' {\n'], s2id)
	for idx in 1 .. 36 {
		full << encode_arm(idx, idx == 24)
	}
	full << enc_code(['\t\t', 'else', ' {', " '", 'none', "' }\n", '\t}\n', '}\n'], s2id)

	// Direct check: line 42 (extra space before port + restored space before weight = 2 ws diffs from line 41)
	// still matches and extrapolates lines 43..46 cleanly.
	te_probe := TemplateExtrapolator{}
	p_l42 := te_probe.propose(full[..entry_41_end], &dmap, 255)
	assert p_l42.source == 'template' && p_l42.draft.len >= 40
	assert dec_code(p_l42.draft, strs).starts_with('\tEntry{ id: 42,  port: 8042, weight: 215 },\n')

	// Direct check: line 74 ('  node_24' with 2 separate space tokens) matches and emits clean 'node_25'.
	mut arms_to_24 := enc_code(['pub', ' fn', ' route', '(', 'id', ' int', ')', ' string', ' {\n',
		'\treturn', ' match', ' id', ' {\n'], s2id)
	for idx in 1 .. 25 {
		arms_to_24 << encode_arm(idx, idx == 24)
	}
	p_a24 := te_probe.propose(arms_to_24, &dmap, 255)
	assert p_a24.source == 'template' && p_a24.draft.len >= 40
	assert dec_code(p_a24.draft, strs).starts_with("\t\t25 { 'node_25' }\n\t\t26 { 'node_26' }\n")

	// End-to-end replay simulation across the entire file: <= 8 template hits.
	mut te := TemplateExtrapolator{}
	mut sam := new_replay_sam(8192)
	mut pos := 4
	sam.ingest(full[..pos])
	for pos < full.len {
		rem := full.len - pos
		mtp_len := if rem < 15 { rem } else { 15 }
		mtp_cand := full[pos..pos + mtp_len].clone()
		sm := sam.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te.try_propose_over_replay(full[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < full.len && tpl_draft[acc] == full[pos + acc] {
				acc++
			}
			te.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= full.len { acc + 1 } else { full.len - pos }
			for k in 0 .. step {
				sam.extend(full[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= full.len { mtp_len } else { full.len - pos }
			for k in 0 .. step {
				sam.extend(full[pos + k])
			}
			pos += step
		}
	}
	assert te.hits >= 4 && te.hits <= 8
	assert te.total_accepted > u64(full.len * 75 / 100)
}

fn test_code_extrap_r17_creative_svg_stops_and_html_css_majority() {
	dmap, s2id, strs := make_code_test_vocab([
		'      ', '<stop', ' offset', '="', '%"', ' ', ' stop', '-color', '="#', ' stop-opacity',
		'"/>\n', '050518', '0d1030', '1a1a4a', 'fffbe0', 'ffeeb8', 'ffe9a0',
		'    ', '   ', ' --', 'bg', 'surface', '-2', 'text', '-muted', ':', ' #', ';\n',
		'f4f6fa', 'ffffff', 'eef1f6', '1e2430', '6b7686', '12151c', '1c212c', '252b38', 'e8ebf2',
		'border', ' 1px', ' solid', ' var', '(--', 'border', ');\n', ' none',
		'color', 'text', ' #fff',
		'The', ' quick', ' brown', ' fox', ' jumps', ' over',
	])
	te := TemplateExtrapolator{}

	// 1. SVG <stop> double-space alignment padding (0%"  stop-color) bridged cleanly to 1-space stop-color.
	svg_stops := enc_code([
		'      ', '<stop', ' offset', '="', '0', '%"', ' ', ' stop', '-color', '="#', '050518', '"/>\n',
		'      ', '<stop', ' offset', '="', '45', '%"', ' stop', '-color', '="#', '0d1030', '"/>\n',
		'      ', '<stop', ' offset', '="', '80',
	], s2id)
	p_stop := te.propose(svg_stops, &dmap, 63)
	assert p_stop.source == 'wildcard'
	assert dec_code(p_stop.draft, strs) == '%" stop-color="#'

	// 2. Single-prior <stop> with double-space padding emits clean 1-space attribute bridge.
	svg_single := enc_code([
		'      ', '<stop', ' offset', '="', '0', '%"', ' ', ' stop', '-color', '="#', '050518', '"/>\n',
		'      ', '<stop', ' offset', '="', '45',
	], s2id)
	p_single := te.propose(svg_single, &dmap, 63)
	assert p_single.source == 'wildcard'
	assert dec_code(p_single.draft, strs) == '%" stop-color="#'

	// 3. CSS :root -> [data-theme="dark"] mirror reports matched_periods >= 3 after 3 mirrored props.
	css_mirror := enc_code([
		'   ', ' --', 'bg', ':', ' #', 'f4f6fa', ';\n',
		'   ', ' --', 'surface', ':', ' #', 'ffffff', ';\n',
		'   ', ' --', 'surface', '-2', ':', ' #', 'eef1f6', ';\n',
		'   ', ' --', 'text', ':', ' #', '1e2430', ';\n',
		'   ', ' --', 'text', '-muted', ':', ' #', '6b7686', ';\n',
		'   ', ' --', 'bg', ':', ' #', '12151c', ';\n',
		'   ', ' --', 'surface', ':', ' #', '1c212c', ';\n',
		'   ', ' --', 'surface', '-2', ':', ' #', '252b38', ';\n',
		'   ', ' --', 'text', ':', ' #', 'e8ebf2', ';\n',
	], s2id)
	p_mir := te.propose(css_mirror, &dmap, 63)
	assert p_mir.source == 'wildcard' && p_mir.matched_periods >= 3
	assert dec_code(p_mir.draft, strs) == '    --text-muted: #'

	// 4. CSS repeated declaration majority recall ignores outlier (border: none; / color: #fff;).
	css_border := enc_code([
		'    ', 'border', ':', ' 1px', ' solid', ' var', '(--', 'border', ');\n',
		'    ', 'border', ':', ' none', ';\n',
		'    ', 'border', ':', ' 1px', ' solid', ' var', '(--', 'border', ');\n',
		'    ', 'border', ':',
	], s2id)
	p_border := te.propose(css_border, &dmap, 63)
	assert p_border.source == 'wildcard' && p_border.matched_periods == 2
	assert dec_code(p_border.draft, strs) == ' 1px solid var(--border);\n'

	css_color := enc_code([
		'    ', 'color', ':', ' var', '(--', 'text', ');\n',
		'    ', 'color', ':', ' var', '(--', 'text', ');\n',
		'    ', 'color', ':', ' #fff', ';\n',
		'    ', 'color', ':',
	], s2id)
	p_color := te.propose(css_color, &dmap, 63)
	assert p_color.source == 'wildcard' && p_color.matched_periods == 2
	assert dec_code(p_color.draft, strs) == ' var(--text);\n'

	// 5. Zero false positives on English prose.
	prose := enc_code([
		'The', ' quick', ' brown', ' fox', ' jumps', '\n',
		'The', ' quick', ' brown', ' fox', ' over', '\n',
		'The', ' quick',
	], s2id)
	assert te.propose(prose, &dmap, 63).draft.len == 0
}

fn test_code_extrap_r19_python_defs_and_csharp_props_short_mtp_replay() {
	dmap, s2id, _ := make_code_test_vocab([
		'RECORDS', ' =', ' [', '\n', '    ', "{'id': ", ", 'x': ", ", 'y': ", ", 'tag': 'row_",
		"'},", ']', 'def', ' handler_', '(x:', ' int)', ' ->', ' int:', 'return', ' x', ' + ',
		'public', ' class', ' MetricsDto', '{', '}', ' int', ' Metric', ' { get; set; } = ',
		' { get set; } = ', ';', ' GetMetric(int id)', '        switch (id)', '        {',
		'            case ', ': return Metric', '            default: return 0;', '        }',
	])

	// 1. fresh_python_defs: 50 RECORDS dicts + 20 def handler_N blocks with 3-token MTP + SAM.
	mut py := enc_code(['RECORDS', ' =', ' [', '\n'], s2id)
	for i in 1 .. 51 {
		py << enc_code(['    ', "{'id': ", '${i}', ", 'x': ", '${i * 10}', ", 'y': ",
			'${15 + i * 5}', ", 'tag': 'row_", '${i}', "'},", '\n'], s2id)
	}
	py << enc_code([']', '\n', '\n'], s2id)
	for i in 1 .. 21 {
		py << enc_code(['def', ' handler_', '${i}', '(x:', ' int)', ' ->', ' int:', '\n', '    ',
			'return', ' x', ' + ', '1', '\n', '\n'], s2id)
	}
	mut te_py := TemplateExtrapolator{}
	mut sam_py := new_replay_sam(8192)
	mut sam_py_hits := u64(0)
	mut pos := 0
	for pos < py.len {
		rem := py.len - pos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := py[pos..pos + mtp_len].clone()
		sm := sam_py.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te_py.try_propose_over_replay(py[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < py.len && tpl_draft[acc] == py[pos + acc] {
				acc++
			}
			te_py.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= py.len { acc + 1 } else { py.len - pos }
			for k in 0 .. step {
				sam_py.extend(py[pos + k])
			}
			pos += step
		} else if used_replay {
			sam_py_hits++
			mut acc := 0
			for acc < sm.draft.len && pos + acc < py.len && sm.draft[acc] == py[pos + acc] {
				acc++
			}
			step := if pos + acc + 1 <= py.len { acc + 1 } else { py.len - pos }
			for k in 0 .. step {
				sam_py.extend(py[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= py.len { mtp_len } else { py.len - pos }
			for k in 0 .. step {
				sam_py.extend(py[pos + k])
			}
			pos += step
		}
	}
	assert te_py.hits + sam_py_hits <= 8
	assert te_py.total_accepted > u64(py.len * 80 / 100)

	// 2. fresh_csharp_props: 50 MetricN properties (with typo on Metric23) + 30 switch cases.
	mut cs := enc_code(['public', ' class', ' MetricsDto', '\n', '{', '\n'], s2id)
	for i in 1 .. 51 {
		prop_body := if i == 23 { ' { get set; } = ' } else { ' { get; set; } = ' }
		cs << enc_code(['    ', 'public', ' int', ' Metric', '${i}', prop_body, '${i * 10}',
			';', '\n'], s2id)
	}
	cs << enc_code(['\n', '    ', 'public', ' int', ' GetMetric(int id)', '\n', '    ', '{', '\n',
		'        switch (id)', '\n', '        {', '\n'], s2id)
	for i in 1 .. 31 {
		cs << enc_code(['            case ', '${i}', ': return Metric', '${i}', ';', '\n'], s2id)
	}
	cs << enc_code(['            default: return 0;', '\n', '        }', '\n', '    ', '}', '\n',
		'}', '\n'], s2id)
	mut te_cs := TemplateExtrapolator{}
	mut sam_cs := new_replay_sam(8192)
	mut sam_cs_hits := u64(0)
	pos = 0
	for pos < cs.len {
		rem := cs.len - pos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := cs[pos..pos + mtp_len].clone()
		sm := sam_cs.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te_cs.try_propose_over_replay(cs[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < cs.len && tpl_draft[acc] == cs[pos + acc] {
				acc++
			}
			te_cs.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= cs.len { acc + 1 } else { cs.len - pos }
			for k in 0 .. step {
				sam_cs.extend(cs[pos + k])
			}
			pos += step
		} else if used_replay {
			sam_cs_hits++
			mut acc := 0
			for acc < sm.draft.len && pos + acc < cs.len && sm.draft[acc] == cs[pos + acc] {
				acc++
			}
			step := if pos + acc + 1 <= cs.len { acc + 1 } else { cs.len - pos }
			for k in 0 .. step {
				sam_cs.extend(cs[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= cs.len { mtp_len } else { cs.len - pos }
			for k in 0 .. step {
				sam_cs.extend(cs[pos + k])
			}
			pos += step
		}
	}
	assert te_cs.hits + sam_cs_hits <= 9
	assert te_cs.total_accepted > u64(cs.len * 75 / 100)

	// 3. Guard tpl_beats_stale_sam: cold 1D template must not override SAM on 1-token MTP
	// or 2-period post-typo matches (fresh_csharp_props Metric11 -> Metric10 regression).
	mut typo_ctx := enc_code(['    ', 'public', ' int', ' Metric', '10', ' { get; set; } = ',
		'120', ';', '\n', '    ', 'public', ' int', ' Metric', '11', ' { get; set; } = ', '130',
		';', '\n'], s2id)
	replay_stub := enc_code(['    ', 'public', ' int', ' Metric', '10', ' { get; set; } = ',
		'100', ';', '\n'], s2id)
	mut te_guard := TemplateExtrapolator{}
	assert te_guard.try_propose_over_replay(typo_ctx, &dmap, replay_stub[..1], replay_stub,
		true, 0, 511).len == 0
	assert te_guard.try_propose_over_replay(typo_ctx, &dmap, replay_stub[..3], replay_stub,
		true, 0, 511).len == 0
	// After 3 clean consecutive periods with >=2-token MTP agreement, template overrides stale SAM.
	typo_ctx << enc_code(['    ', 'public', ' int', ' Metric', '12', ' { get; set; } = ', '140',
		';', '\n'], s2id)
	assert te_guard.try_propose_over_replay(typo_ctx, &dmap, replay_stub[..3], replay_stub,
		true, 0, 511).len >= 6
}
