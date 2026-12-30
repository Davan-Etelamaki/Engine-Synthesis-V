// Scope: Fail-closed CUDA VMM FFI driver handle caching and peer-access descriptor verification under -d cuda.
// Targets: vmm_load_api, g_vmm_api_cache, vmm_build_access_descs, vmm_resolve_access_descs, and vmm_map_chunk.
// Invariants: CUDA driver/GPU must be enabled and present; repeated vmm_load_api calls return
//             identical cached function pointers, peer access descriptors include local + unique
//             VMM-capable peer-accessible devices with RW flags, invalid devices fail closed, and
//             a live VMM map/H2D/D2H/unmap round-trip verifies real RW access on device 0.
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
	assert api1.dev_get_attr == api2.dev_get_attr
	assert g_vmm_api_cache.available == true
	assert g_vmm_api_cache.handle != unsafe { nil }
}

fn test_vmm_peer_access_descs_and_live_map_roundtrip() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA driver/GPU required for VMM peer access test'
	dev_cnt := device_count()
	api := vmm_load_api() or { panic('vmm_load_api returned none on CUDA-enabled host') }

	single := vmm_build_access_descs(0, [])
	assert single.len == 1
	assert single[0].location.loc_type == cu_mem_location_type_device
	assert single[0].location.id == 0
	assert single[0].flags == cu_mem_access_flags_prot_readwrite

	multi := vmm_build_access_descs(1, [0, 1, 2, 2, -1, 3])
	assert multi.len == 4
	expected_ids := [i32(1), 0, 2, 3]
	for i, exp_id in expected_ids {
		assert multi[i].location.loc_type == cu_mem_location_type_device
		assert multi[i].location.id == exp_id
		assert multi[i].flags == cu_mem_access_flags_prot_readwrite
	}

	rc_neg, _ := vmm_resolve_access_descs(api, -1)
	assert rc_neg == es_err_invalid_arg
	rc_oob, _ := vmm_resolve_access_descs(api, dev_cnt)
	assert rc_oob == es_err_invalid_arg
	assert vmm_map_chunk(0, 0, 0, -1) == es_err_invalid_arg

	rc_live, live_descs := vmm_resolve_access_descs(api, 0)
	assert rc_live == 0
	assert live_descs.len >= 1
	assert live_descs.len <= dev_cnt
	assert live_descs[0].location.id == 0
	assert live_descs[0].location.loc_type == cu_mem_location_type_device
	assert live_descs[0].flags == cu_mem_access_flags_prot_readwrite
	for i := 1; i < live_descs.len; i++ {
		id := int(live_descs[i].location.id)
		assert id > 0 && id < dev_cnt
		assert live_descs[i].location.loc_type == cu_mem_location_type_device
		assert live_descs[i].flags == cu_mem_access_flags_prot_readwrite
		mut can := 0
		assert C.cudaDeviceCanAccessPeer(&can, id, 0) == 0
		assert can != 0
		assert api.dev_get_attr != unsafe { nil }
		f_attr := unsafe { FnCuDeviceGetAttribute(api.dev_get_attr) }
		mut vmm_ok := 0
		assert f_attr(&vmm_ok, cu_device_attribute_virtual_memory_management_supported,
			i32(id)) == 0
		assert vmm_ok != 0
	}

	gran := vmm_alloc_granularity(0) or { panic('vmm_alloc_granularity failed: ${err}') }
	assert gran >= 128
	va := vmm_reserve_va(gran, gran) or { panic('vmm_reserve_va failed: ${err}') }
	mut mapped := false
	mut handle := u64(0)
	defer {
		if mapped {
			assert vmm_unmap_chunk(va, gran) == 0
		}
		if handle != 0 {
			assert vmm_release_physical(handle) == 0
		}
		assert vmm_free_va(va, gran) == 0
	}
	handle = vmm_create_physical(gran, 0) or { panic('vmm_create_physical failed: ${err}') }
	assert vmm_map_chunk(va, gran, handle, 0) == 0
	mapped = true

	// Verify real RW access across both ends of the mapped VMM range via H2D + D2H readback.
	mut src_head := []u8{len: 64}
	mut src_tail := []u8{len: 64}
	mut dst_head := []u8{len: 64}
	mut dst_tail := []u8{len: 64}
	for i := 0; i < 64; i++ {
		src_head[i] = u8((i * 7 + 19) & 0xff)
		src_tail[i] = u8((i * 11 + 83) & 0xff)
		dst_head[i] = u8(0xa5)
		dst_tail[i] = u8(0x5a)
	}
	stream := Stream(unsafe { nil })
	assert memcpy_async(unsafe { voidptr(va) }, src_head.data, u64(src_head.len),
		cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(unsafe { voidptr(va + gran - 64) }, src_tail.data, u64(src_tail.len),
		cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(dst_head.data, unsafe { voidptr(va) }, u64(dst_head.len),
		cuda_memcpy_device_to_host, stream) == 0
	assert memcpy_async(dst_tail.data, unsafe { voidptr(va + gran - 64) }, u64(dst_tail.len),
		cuda_memcpy_device_to_host, stream) == 0
	assert stream_synchronize(stream) == 0
	assert dst_head == src_head
	assert dst_tail == src_tail
}
