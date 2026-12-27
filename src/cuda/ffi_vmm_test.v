// Tests CUDA VMM FFI driver handle caching (avoiding repeated dlopen refcount leaks)
// and zero-argument idempotency for vmm_free_va, vmm_unmap_chunk, and vmm_release_physical.
module cuda

fn test_vmm_load_api_caches_driver_handle() {
	first := vmm_load_api()
	second := vmm_load_api()
	assert g_vmm_api_cache.loaded == true
	if api1 := first {
		api2 := second or { panic('cached vmm_load_api returned none after success') }
		assert api1.reserve == api2.reserve
		assert api1.map_chunk == api2.map_chunk
		assert api1.set_access == api2.set_access
		assert api1.unmap_chunk == api2.unmap_chunk
		assert g_vmm_api_cache.available == true
		assert g_vmm_api_cache.handle != unsafe { nil }
	} else {
		assert second == none
		assert g_vmm_api_cache.available == false
	}
}

fn test_vmm_zero_arg_noop_guards() {
	assert vmm_free_va(0, 0) == 0
	assert vmm_unmap_chunk(0, 0) == 0
	assert vmm_release_physical(0) == 0
}
