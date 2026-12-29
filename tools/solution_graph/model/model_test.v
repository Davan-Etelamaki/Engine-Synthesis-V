// Scope: Unit tests for solution_graph/model shared graph types and pure helpers.
module model

fn test_model_helpers() {
	e := GraphEdge{
		from: 'fn:a.b'
		kind: edge_kind_calls
		to:   'fn:c.d'
	}
	assert edge_key(e) == 'fn:a.b|calls|fn:c.d'
	assert is_tracked_config_struct('RuntimeConfig')
	assert !is_tracked_config_struct('Unrelated')
	assert rel_path_from('/repo', '/repo/src/a.v') == 'src/a.v'
	assert rel_path_from('.', './src/a.v') == 'src/a.v'
	assert strip_type_wrappers('map[string]map[int]&Inner') == 'Inner'
	assert strip_type_wrappers('[]mut ?pkg.Item[T]') == 'Item'
	assert is_parser_or_knob_fn(GraphNode{
		name: 'parse_args'
		file: 'src/config/cli.v'
	})
	assert !is_parser_or_knob_fn(GraphNode{
		name: 'run_step'
		file: 'src/model/step.v'
	})
}
