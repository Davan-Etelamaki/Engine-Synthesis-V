module cuda

import sync

#flag linux -ldl
#include <dlfcn.h>

fn C.dlclose(handle voidptr) int

// CUDA Driver Virtual Memory Management (VMM) FFI loaded dynamically via
// dlopen("libcuda.so.1") / dlsym so non-driver hosts link and build cleanly.
struct CuMemLocation {
	loc_type u32
	id       i32
}

struct CuMemAllocationProp {
	alloc_type             u32
	requested_handle_types u32
	location               CuMemLocation
	win32_handle_meta_data voidptr
	compression_type       u8
	gpu_direct_rdma        u8
	usage                  u16
	reserved               [4]u8
}

struct CuMemAccessDesc {
	location CuMemLocation
	flags    u32
}

type FnCuMemAddressReserve = fn (ptr &u64, size u64, alignment u64, addr u64, flags u64) int
type FnCuMemAddressFree = fn (ptr u64, size u64) int
type FnCuMemGetAllocationGranularity = fn (granularity &u64, prop &CuMemAllocationProp, option u32) int
type FnCuMemCreate = fn (handle &u64, size u64, prop &CuMemAllocationProp, flags u64) int
type FnCuMemMap = fn (ptr u64, size u64, offset u64, handle u64, flags u64) int
type FnCuMemSetAccess = fn (ptr u64, size u64, desc &CuMemAccessDesc, count u64) int
type FnCuMemUnmap = fn (ptr u64, size u64) int
type FnCuMemRelease = fn (handle u64) int
type FnCuMemExportToShareableHandle = fn (shareable_handle voidptr, handle u64, handle_type u32, flags u64) int
type FnCuMemImportFromShareableHandle = fn (handle &u64, os_handle voidptr, sh_handle_type u32) int

const cu_mem_handle_type_posix_fd = u32(1)

struct VmmDriverApi {
	reserve       voidptr
	free_va       voidptr
	granularity   voidptr
	create_phys   voidptr
	map_chunk     voidptr
	set_access    voidptr
	unmap_chunk   voidptr
	release_phys  voidptr
	export_handle voidptr
	import_handle voidptr
}

struct VmmDriverApiCache {
mut:
	mu        &sync.Mutex = sync.new_mutex()
	loaded    bool
	available bool
	handle    voidptr
	api       VmmDriverApi
}

const g_vmm_api_cache = &VmmDriverApiCache{
	mu: sync.new_mutex()
}

fn vmm_load_api() ?VmmDriverApi {
	mut cache := unsafe { g_vmm_api_cache }
	cache.mu.lock()
	defer {
		cache.mu.unlock()
	}
	if cache.loaded {
		if cache.available {
			return cache.api
		}
		return none
	}
	mut h := C.dlopen(c'libcuda.so.1', vmm_rtld_lazy | vmm_rtld_local | vmm_rtld_noload)
	if h == unsafe { nil } {
		h = C.dlopen(c'libcuda.so.1', vmm_rtld_lazy | vmm_rtld_local)
	}
	if h == unsafe { nil } {
		cache.loaded = true
		cache.available = false
		return none
	}
	api := VmmDriverApi{
		reserve:       C.dlsym(h, c'cuMemAddressReserve')
		free_va:       C.dlsym(h, c'cuMemAddressFree')
		granularity:   C.dlsym(h, c'cuMemGetAllocationGranularity')
		create_phys:   C.dlsym(h, c'cuMemCreate')
		map_chunk:     C.dlsym(h, c'cuMemMap')
		set_access:    C.dlsym(h, c'cuMemSetAccess')
		unmap_chunk:   C.dlsym(h, c'cuMemUnmap')
		release_phys:  C.dlsym(h, c'cuMemRelease')
		export_handle: C.dlsym(h, c'cuMemExportToShareableHandle')
		import_handle: C.dlsym(h, c'cuMemImportFromShareableHandle')
	}
	if api.reserve == unsafe { nil } || api.free_va == unsafe { nil }
		|| api.granularity == unsafe { nil } || api.create_phys == unsafe { nil }
		|| api.map_chunk == unsafe { nil } || api.set_access == unsafe { nil }
		|| api.unmap_chunk == unsafe { nil } || api.release_phys == unsafe { nil } {
		C.dlclose(h)
		cache.loaded = true
		cache.available = false
		return none
	}
	cache.handle = h
	cache.api = api
	cache.loaded = true
	cache.available = true
	return api
}

pub fn vmm_available() bool {
	if !is_cuda_enabled() {
		return false
	}
	_ := vmm_load_api() or { return false }
	return true
}

pub fn vmm_alloc_granularity(device int) !u64 {
	api := vmm_load_api() or { return error('CUDA driver VMM unavailable') }
	prop := CuMemAllocationProp{
		alloc_type: cu_mem_allocation_type_pinned
		location:   CuMemLocation{
			loc_type: cu_mem_location_type_device
			id:       i32(device)
		}
	}
	mut gran := u64(0)
	f := unsafe { FnCuMemGetAllocationGranularity(api.granularity) }
	rc := f(&gran, &prop, cu_mem_alloc_granularity_minimum)
	if rc != 0 {
		return error('cuMemGetAllocationGranularity failed: rc=${rc}')
	}
	return gran
}

pub fn vmm_reserve_va(size u64, alignment u64) !u64 {
	api := vmm_load_api() or { return error('CUDA driver VMM unavailable') }
	mut ptr := u64(0)
	f := unsafe { FnCuMemAddressReserve(api.reserve) }
	rc := f(&ptr, size, alignment, 0, 0)
	if rc != 0 {
		return error('cuMemAddressReserve(${size}) failed: rc=${rc}')
	}
	return ptr
}

pub fn vmm_free_va(ptr u64, size u64) int {
	if ptr == 0 || size == 0 {
		return 0
	}
	api := vmm_load_api() or { return es_err_unsupported }
	f := unsafe { FnCuMemAddressFree(api.free_va) }
	return f(ptr, size)
}

pub fn vmm_create_physical(size u64, device int) !u64 {
	api := vmm_load_api() or { return error('CUDA driver VMM unavailable') }
	prop := CuMemAllocationProp{
		alloc_type: cu_mem_allocation_type_pinned
		location:   CuMemLocation{
			loc_type: cu_mem_location_type_device
			id:       i32(device)
		}
	}
	mut handle := u64(0)
	f := unsafe { FnCuMemCreate(api.create_phys) }
	rc := f(&handle, size, &prop, 0)
	if rc != 0 {
		return error('cuMemCreate(${size}) failed: rc=${rc}')
	}
	return handle
}

pub fn vmm_map_chunk(va u64, size u64, handle u64, device int) int {
	api := vmm_load_api() or { return es_err_unsupported }
	f_map := unsafe { FnCuMemMap(api.map_chunk) }
	rc_map := f_map(va, size, 0, handle, 0)
	if rc_map != 0 {
		return rc_map
	}
	desc := CuMemAccessDesc{
		location: CuMemLocation{
			loc_type: cu_mem_location_type_device
			id:       i32(device)
		}
		flags:    cu_mem_access_flags_prot_readwrite
	}
	f_acc := unsafe { FnCuMemSetAccess(api.set_access) }
	rc_acc := f_acc(va, size, &desc, 1)
	if rc_acc != 0 {
		f_unmap := unsafe { FnCuMemUnmap(api.unmap_chunk) }
		rc_unmap := f_unmap(va, size)
		if rc_unmap != 0 {
			eprintln('[cuda.vmm] rollback cuMemUnmap failed rc=${rc_unmap}')
		}
		return rc_acc
	}
	return 0
}

pub fn vmm_unmap_chunk(va u64, size u64) int {
	if va == 0 || size == 0 {
		return 0
	}
	api := vmm_load_api() or { return es_err_unsupported }
	f := unsafe { FnCuMemUnmap(api.unmap_chunk) }
	return f(va, size)
}

pub fn vmm_release_physical(handle u64) int {
	if handle == 0 {
		return 0
	}
	api := vmm_load_api() or { return es_err_unsupported }
	f := unsafe { FnCuMemRelease(api.release_phys) }
	return f(handle)
}

pub fn vmm_create_physical_shareable(size u64, device int) !u64 {
	if !is_cuda_enabled() {
		return error('CUDA disabled')
	}
	api := vmm_load_api() or { return error('CUDA driver VMM unavailable') }
	prop := CuMemAllocationProp{
		alloc_type:             cu_mem_allocation_type_pinned
		requested_handle_types: cu_mem_handle_type_posix_fd
		location:               CuMemLocation{
			loc_type: cu_mem_location_type_device
			id:       i32(device)
		}
	}
	mut handle := u64(0)
	f := unsafe { FnCuMemCreate(api.create_phys) }
	rc := f(&handle, size, &prop, 0)
	if rc != 0 {
		return error('cuMemCreate(shareable, ${size}) failed: rc=${rc}')
	}
	return handle
}

pub fn vmm_export_posix_fd(handle u64) !int {
	if !is_cuda_enabled() {
		return error('CUDA disabled')
	}
	api := vmm_load_api() or { return error('CUDA driver VMM unavailable') }
	if api.export_handle == unsafe { nil } {
		return error('cuMemExportToShareableHandle unavailable')
	}
	mut fd := i32(-1)
	f := unsafe { FnCuMemExportToShareableHandle(api.export_handle) }
	rc := f(voidptr(&fd), handle, cu_mem_handle_type_posix_fd, 0)
	if rc != 0 || fd < 0 {
		return error('cuMemExportToShareableHandle failed: rc=${rc} fd=${fd}')
	}
	return int(fd)
}

pub fn vmm_import_posix_fd(fd int) !u64 {
	if !is_cuda_enabled() {
		return error('CUDA disabled')
	}
	if fd < 0 {
		return error('invalid POSIX fd: ${fd}')
	}
	api := vmm_load_api() or { return error('CUDA driver VMM unavailable') }
	if api.import_handle == unsafe { nil } {
		return error('cuMemImportFromShareableHandle unavailable')
	}
	mut handle := u64(0)
	f := unsafe { FnCuMemImportFromShareableHandle(api.import_handle) }
	rc := f(&handle, unsafe { voidptr(u64(fd)) }, cu_mem_handle_type_posix_fd)
	if rc != 0 || handle == 0 {
		return error('cuMemImportFromShareableHandle(fd=${fd}) failed: rc=${rc}')
	}
	return handle
}

