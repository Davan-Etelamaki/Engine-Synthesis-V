// Scope: CPU zero-argument idempotency tests for CUDA VMM FFI teardown helpers.
// Targets: vmm_free_va, vmm_unmap_chunk, and vmm_release_physical.
// Invariants: Zero-length or zero-handle calls return 0 safely without requiring CUDA driver state.
module cuda

fn test_vmm_zero_arg_noop_guards() {
	assert vmm_free_va(0, 0) == 0
	assert vmm_unmap_chunk(0, 0) == 0
	assert vmm_release_physical(0) == 0
}
