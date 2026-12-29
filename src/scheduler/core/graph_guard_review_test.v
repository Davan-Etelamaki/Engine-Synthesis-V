// Scope: Shared CUDA graph pool guard invariant validation.
// Targets: new_shared_graph_pool_guard range/duplicate/shape checks.
// Invariants: malformed layer sets fail closed in validate_pool_invariants.
module core

import contracts

fn test_shared_graph_pool_guard_rejects_out_of_range_and_duplicate_layers() {
	mut bad_range := contracts.new_shared_graph_pool_guard(0, 0xCAFE_0001, 0xBEEF_0001, 32768, 8,
		[0, 8]) or { panic(err) }
	if _ := bad_range.validate_pool_invariants() {
		assert false, 'out-of-range layer must fail validation'
	}
	mut bad_dup := contracts.new_shared_graph_pool_guard(0, 0xCAFE_0001, 0xBEEF_0001, 32768, 8,
		[3, 3]) or { panic(err) }
	if _ := bad_dup.validate_pool_invariants() {
		assert false, 'duplicate layer must fail validation'
	}
	mut bad_model := contracts.new_shared_graph_pool_guard(0, 0xCAFE_0001, 0xBEEF_0001, 32768, 0,
		[0]) or { panic(err) }
	if _ := bad_model.validate_pool_invariants() {
		assert false, 'zero model layers must fail validation'
	}
	mut ok := contracts.new_shared_graph_pool_guard(0, 0xCAFE_0001, 0xBEEF_0001, 32768, 8,
		[0, 7]) or { panic(err) }
	ok.validate_pool_invariants() or { panic(err) }
}
