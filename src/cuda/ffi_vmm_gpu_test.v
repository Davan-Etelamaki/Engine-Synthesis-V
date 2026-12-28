// Scope: Fail-closed CUDA VMM FFI driver handle caching verification under -d cuda.
// Targets: vmm_load_api and g_vmm_api_cache (avoiding repeated dlopen refcount leaks).
// Invariants: CUDA driver/GPU must be enabled and present; repeated vmm_load_api calls return
//             identical cached function pointers and keep a non-nil driver handle.
module cuda

fn test_vmm_load_api_caches_driver_handle() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA driver/GPU required for VMM FFI cache test'
	first := vmm_load_api()
	second := vmm_load_api()
	assert g_vmm_api_cache.loaded == true
	api1 := first or { panic('vmm_load_api returned none on CUDA-enabled host') }
	api2 := second or { panic('cached vmm_load_api returned none after success') }
	assert api1.reserve == api2.reserve
	assert api1.map_chunk == api2.map_chunk
	assert api1.set_access == api2.set_access
	assert api1.unmap_chunk == api2.unmap_chunk
	assert g_vmm_api_cache.available == true
	assert g_vmm_api_cache.handle != unsafe { nil }
}
