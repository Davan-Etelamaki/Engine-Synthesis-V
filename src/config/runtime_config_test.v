module config

fn test_draft_mode_knob_descriptor_includes_dflash() {
	descs := knob_descriptors()
	assert 'draft_mode' in descs
	dm := descs['draft_mode']
	assert dm.typ == 'enum'
	assert dm.hot
	assert 'dflash' in dm.enum_values
	assert dm.enum_values == ['mtp', 'dflash', 'ngram', 'off']
}

fn test_server_tools_and_guard_defaults() {
	cfg := RuntimeConfig{}
	assert cfg.server_tools_enabled == true
	assert cfg.searxng_url == 'http://127.0.0.1:8080'
	assert cfg.web_fetch_allowed_nets == ''
	assert cfg.obscura_bin == ''
	assert cfg.memory_data_dir == ''
	assert cfg.guard_score_mode == 'receipt'
	assert cfg.image_guard_mode == 'replace'
	validate_config(cfg) or { panic('default config should be valid: ${err}') }
}

fn test_server_tools_and_guard_descriptors() {
	descs := knob_descriptors()
	for name in ['server_tools_enabled', 'searxng_url', 'web_fetch_allowed_nets', 'obscura_bin',
		'memory_data_dir', 'guard_score_mode', 'image_guard_mode'] {
		assert name in descs
		assert descs[name].hot
	}
	assert descs['server_tools_enabled'].typ == 'bool'
	assert descs['searxng_url'].typ == 'string'
	assert descs['web_fetch_allowed_nets'].typ == 'string'
	assert descs['obscura_bin'].typ == 'string'
	assert descs['memory_data_dir'].typ == 'string'
	assert descs['guard_score_mode'].typ == 'enum'
	assert descs['guard_score_mode'].enum_values == ['off', 'receipt', 'enforce']
	assert descs['image_guard_mode'].typ == 'enum'
	assert descs['image_guard_mode'].enum_values == ['upscale', 'replace', 'reject']
}

fn test_server_tools_and_guard_apply_knob() {
	mut store := new_config_store(RuntimeConfig{})
	store.set_knob('server_tools_enabled', 'false') or { panic('apply failed: ${err}') }
	store.set_knob('searxng_url', 'http://127.0.0.1:9090') or { panic('apply failed: ${err}') }
	store.set_knob('web_fetch_allowed_nets', '127.0.0.0/8,10.0.0.0/8') or {
		panic('apply failed: ${err}')
	}
	store.set_knob('obscura_bin', '/usr/local/bin/obscura') or { panic('apply failed: ${err}') }
	store.set_knob('memory_data_dir', '/var/lib/esv/memory') or { panic('apply failed: ${err}') }
	store.set_knob('guard_score_mode', 'enforce') or { panic('apply failed: ${err}') }
	store.set_knob('image_guard_mode', 'reject') or { panic('apply failed: ${err}') }

	snap := store.snapshot()
	assert snap.server_tools_enabled == false
	assert snap.searxng_url == 'http://127.0.0.1:9090'
	assert snap.web_fetch_allowed_nets == '127.0.0.0/8,10.0.0.0/8'
	assert snap.obscura_bin == '/usr/local/bin/obscura'
	assert snap.memory_data_dir == '/var/lib/esv/memory'
	assert snap.guard_score_mode == 'enforce'
	assert snap.image_guard_mode == 'reject'

	assert snap.knob_json_value('server_tools_enabled') == 'false'
	assert snap.knob_json_value('searxng_url') == '"http://127.0.0.1:9090"'
	assert snap.knob_json_value('web_fetch_allowed_nets') == '"127.0.0.0/8,10.0.0.0/8"'
	assert snap.knob_json_value('obscura_bin') == '"/usr/local/bin/obscura"'
	assert snap.knob_json_value('memory_data_dir') == '"/var/lib/esv/memory"'
	assert snap.knob_json_value('guard_score_mode') == '"enforce"'
	assert snap.knob_json_value('image_guard_mode') == '"reject"'
}

fn test_guard_enum_rejection() {
	mut store := new_config_store(RuntimeConfig{})
	if _ := store.set_knob('guard_score_mode', 'invalid_mode') {
		assert false, 'expected guard_score_mode invalid_mode to be rejected'
	}
	if _ := store.set_knob('image_guard_mode', 'blur') {
		assert false, 'expected image_guard_mode blur to be rejected'
	}
	snap := store.snapshot()
	assert snap.guard_score_mode == 'receipt'
	assert snap.image_guard_mode == 'replace'
}
