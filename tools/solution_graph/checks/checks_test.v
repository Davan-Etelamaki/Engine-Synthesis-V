// Scope: Unit tests for solution_graph/checks registry, line filters, and visibility checks.
module checks

fn test_registry_and_line_filter() {
	mut reg := new_check_registry('', '')
	assert reg.is_check_enabled(check_swallowed_error_or)
	assert reg.is_check_enabled(check_visibility_downgrade)
	lf := parse_line_filter_spec('src/a.v:10-20')
	assert lf.matches('src/a.v', 15)
	assert !lf.matches('src/a.v', 25)
	assert !lf.matches('src/b.v', 15)
}

fn test_compare_visibility_downgrades() {
	head_src := 'module demo\npub fn alpha() int { return 1 }\n'
	work_src := 'module demo\nfn alpha() int { return 1 }\n'
	diags := compare_visibility_downgrades(head_src, work_src, 'src/demo/a.v')
	assert diags.len == 1
	assert diags[0].check_id == check_visibility_downgrade
	assert diags[0].severity == 'error'
}
