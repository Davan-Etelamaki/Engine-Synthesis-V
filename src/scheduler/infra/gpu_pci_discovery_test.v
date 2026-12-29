// Scope: Physical PCI bus id discovery for the cross-process GPU budget ledger.
// Targets: discover_gpu_pci_bus_id, resolve_gpu_pci_bus_id_from_link, sanitize_pci_bus_id.
// Invariants & Bounds: symlink chains resolve to the BDF leaf; missing links, non-BDF short leaves,
//   and non-PCI leaves fail closed with descriptive errors (Law 33); host sysfs success/failure
//   branch matches os.real_path exactly; sanitized id is filesystem-safe.
// Roofline: O(path components) sysfs realpath + string scan; no GPU kernels.
module infra

import config
import model.qwen4
import os

fn gpu_pci_write_file(path string, content string) {
	os.write_file(path, content) or { panic(err) }
}

// Builds a nested synthetic sysfs tree with card symlink and device symlink so
// os.real_path(link) resolves to root/devices/pci0000:00/<bdf>.
fn gpu_pci_make_link(root string, card string, bdf string) string {
	bdf_dir := os.join_path(root, 'devices', 'pci0000:00', bdf)
	card_dir := os.join_path(bdf_dir, 'drm', card)
	os.mkdir_all(card_dir) or { panic(err) }
	device_link := os.join_path(card_dir, 'device')
	os.symlink('../..', device_link) or { panic(err) }
	drm_dir := os.join_path(root, 'drm')
	os.mkdir_all(drm_dir) or { panic(err) }
	card_link := os.join_path(drm_dir, card)
	rel_target := os.join_path('..', 'devices', 'pci0000:00', bdf, 'drm', card)
	os.symlink(rel_target, card_link) or { panic(err) }
	return os.join_path(card_link, 'device')
}

fn test_gpu_pci_discovery_synthetic_layouts_and_errors() {
	tmp := os.join_path(os.temp_dir(), 'es_gpu_pci_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// Valid nested symlink chain resolves to the physical BDF leaf.
	link1 := gpu_pci_make_link(os.join_path(tmp, 'sys1'), 'card0', '0000:01:00.0')
	got1 := resolve_gpu_pci_bus_id_from_link(link1) or {
		assert false, 'discover failed for synthetic card0: ${err}'
		return
	}
	assert got1 == '0000:01:00.0'
	assert sanitize_pci_bus_id(got1) == '0000_01_00_0'

	// Deeper PCI bridge tree and non-zero card index resolve identically.
	deep_root := os.join_path(tmp, 'sys2')
	bdf_dir := os.join_path(deep_root, 'devices', 'pci0000:00', '0000:00:08.1', '0000:6a:00.0')
	card_dir := os.join_path(bdf_dir, 'drm', 'card10')
	os.mkdir_all(card_dir) or { panic(err) }
	os.symlink('../..', os.join_path(card_dir, 'device')) or { panic(err) }
	drm_dir := os.join_path(deep_root, 'drm')
	os.mkdir_all(drm_dir) or { panic(err) }
	card_link := os.join_path(drm_dir, 'card10')
	os.symlink(os.join_path('..', 'devices', 'pci0000:00', '0000:00:08.1', '0000:6a:00.0', 'drm', 'card10'),
		card_link) or { panic(err) }
	got2 := resolve_gpu_pci_bus_id_from_link(os.join_path(card_link, 'device')) or {
		assert false, 'discover failed for deep PCI tree: ${err}'
		return
	}
	assert got2 == '0000:6a:00.0'

	// Legacy short BDF form has exactly 7 chars and must be accepted.
	link_short := gpu_pci_make_link(os.join_path(tmp, 'sys3'), 'card1', '01:00.0')
	got_short := resolve_gpu_pci_bus_id_from_link(link_short) or {
		assert false, 'discover failed for 7-char BDF: ${err}'
		return
	}
	assert got_short == '01:00.0'
	assert got_short.len == 7

	// Missing link and empty path fail closed.
	mut err_empty := ''
	resolve_gpu_pci_bus_id_from_link('') or { err_empty = err.msg() }
	assert err_empty.contains('no DRM')
	mut err_missing := ''
	resolve_gpu_pci_bus_id_from_link(os.join_path(tmp, 'does-not-exist', 'card0', 'device')) or {
		err_missing = err.msg()
	}
	assert err_missing.contains('no DRM')

	// Leaf shorter than 7 chars is rejected as an invalid PCI device path.
	short_dir := os.join_path(tmp, 'short', 'short')
	os.mkdir_all(short_dir) or { panic(err) }
	mut err_short := ''
	resolve_gpu_pci_bus_id_from_link(short_dir) or { err_short = err.msg() }
	assert err_short.contains('invalid PCI device path')
	// Boundary: exactly 6 chars (even with a colon) is still rejected as invalid path.
	six_dir := os.join_path(tmp, 'six', 'ab:cd.')
	os.mkdir_all(six_dir) or { panic(err) }
	assert 'ab:cd.'.len == 6
	mut err_six := ''
	resolve_gpu_pci_bus_id_from_link(six_dir) or { err_six = err.msg() }
	assert err_six.contains('invalid PCI device path')

	// Leaf length >= 7 without a colon is rejected as non-PCI.
	seven_dir := os.join_path(tmp, 'nonpci', 'abcdefg')
	os.mkdir_all(seven_dir) or { panic(err) }
	mut err_nopci := ''
	resolve_gpu_pci_bus_id_from_link(seven_dir) or { err_nopci = err.msg() }
	assert err_nopci.contains('non-PCI DRM device path')
	long_dir := os.join_path(tmp, 'nonpci', 'nvidia-drm-dev')
	os.mkdir_all(long_dir) or { panic(err) }
	mut err_long := ''
	resolve_gpu_pci_bus_id_from_link(long_dir) or { err_long = err.msg() }
	assert err_long.contains('non-PCI DRM device path')

	// A regular file leaf (not a directory symlink target) still obeys the leaf rules.
	file_link := os.join_path(tmp, 'filedev')
	gpu_pci_write_file(file_link, 'x')
	mut err_file := ''
	resolve_gpu_pci_bus_id_from_link(file_link) or { err_file = err.msg() }
	assert err_file.contains('non-PCI DRM device path')
}

fn test_discover_gpu_pci_bus_id_host_sysfs_contract() {
	link := '/sys/class/drm/card0/device'
	if os.exists(link) {
		resolved := os.real_path(link)
		parts := resolved.trim_right('/').split('/')
		assert parts.len > 0
		expected := parts[parts.len - 1]
		got := discover_gpu_pci_bus_id() or {
			assert false, 'host has DRM card0 link but discovery failed: ${err}'
			return
		}
		assert got == expected
		assert got.len >= 7
		assert got.contains(':')
		// Sanitization keeps the lock filename filesystem-safe.
		san := sanitize_pci_bus_id(got)
		assert san.len > 0
		for ch in san {
			assert (ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `z`) || ch == `_`
		}
	} else {
		mut err_msg := ''
		discover_gpu_pci_bus_id() or { err_msg = err.msg() }
		assert err_msg.contains('no DRM')
	}
	mut dwr_err := false
	_ = new_draft_window_runtime_with_cuda(&qwen4.Qwen4ExpModel{}, &config.RuntimeConfig{}, 1, false) or {
		dwr_err = true
		&DraftWindowRuntime(unsafe { nil })
	}
	assert dwr_err
}

fn test_scratch_pool_release_enforces_small_and_large_bucket_caps() {
	mut pool := new_power_of_two_scratch_pool()
	// Small bucket (1024 B < 1 MiB) capped at scratch_pool_max_per_bucket (8).
	mut small_handles := []ScratchBufferHandle{cap: scratch_pool_max_per_bucket + 4}
	for _ in 0 .. scratch_pool_max_per_bucket + 4 {
		small_handles << pool.acquire(1024)
	}
	small_bucket := small_handles[0].bucket
	for i := 0; i < small_handles.len; i++ {
		pool.release(mut small_handles[i])
		assert !small_handles[i].active
		if i >= scratch_pool_max_per_bucket {
			assert small_handles[i].data.len == 0
		}
	}
	assert pool.free_count(small_bucket) == scratch_pool_max_per_bucket
	assert pool.returns == u64(scratch_pool_max_per_bucket + 4)

	// Large bucket (1 MiB >= 1 MiB) capped at scratch_pool_large_bucket_cap (2).
	mut large_handles := []ScratchBufferHandle{cap: scratch_pool_large_bucket_cap + 3}
	for _ in 0 .. scratch_pool_large_bucket_cap + 3 {
		large_handles << pool.acquire(u32(1 << 20))
	}
	large_bucket := large_handles[0].bucket
	assert large_handles[0].capacity == u64(1 << 20)
	for i := 0; i < large_handles.len; i++ {
		pool.release(mut large_handles[i])
		assert !large_handles[i].active
		if i >= scratch_pool_large_bucket_cap {
			assert large_handles[i].data.len == 0
		}
	}
	assert pool.free_count(large_bucket) == scratch_pool_large_bucket_cap
	assert pool.returns == u64(scratch_pool_max_per_bucket + 4 + scratch_pool_large_bucket_cap + 3)
}
