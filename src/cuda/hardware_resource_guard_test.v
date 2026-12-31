// Scope: Unit and live-host tests for HardwareResourceSnapshot and fail-closed Host RAM Guard.
// Targets: /proc/meminfo parsing, nested cgroup v2/v1 resolution, PSI/bottleneck classification,
//          guard_host_ram_alloc, reserve/release race prevention, clamp_host_ram_budget_bytes, and live probe.
// Invariants: Missing/corrupt meminfo fails closed, nested cgroup limits clamp effective RAM,
//             and cumulative reservations cannot exceed allocatable headroom.
module cuda

import os
import sys

@[inline]
fn saturating_sub_u64(a u64, b u64) u64 { return sys.saturating_sub_u64(a, b) }

@[inline]
fn saturating_add_u64(a u64, b u64) u64 { return sys.saturating_add_u64(a, b) }

@[inline]
fn checked_kib_to_bytes(kib u64) u64 { return sys.checked_kib_to_bytes(kib) }

@[inline]
fn checked_mib_to_bytes(mib int) u64 { return sys.checked_mib_to_bytes(mib) }

fn parse_proc_meminfo(raw string) sys.ProcMemInfo { return sys.parse_proc_meminfo(raw) }

fn parse_cgroup_v2_path(proc_self_cgroup string) string {
	return sys.parse_cgroup_v2_path(proc_self_cgroup)
}

fn parse_cgroup_v1_memory_path(proc_self_cgroup string) string {
	return sys.parse_cgroup_v1_memory_path(proc_self_cgroup)
}

fn read_cgroup_mem_for_root(proc_self_cgroup string, cgroup_root string) sys.CgroupMemReading {
	return sys.read_cgroup_mem_for_root(proc_self_cgroup, cgroup_root)
}

fn parse_psi_line(raw string) PsiPressure { return sys.parse_psi_line(raw) }

fn compute_effective_available(mem_avail u64, cg sys.CgroupMemReading, configured_limit u64, rss_bytes u64, pinned_bytes u64) u64 {
	return sys.compute_effective_available(mem_avail, cg, configured_limit, rss_bytes, pinned_bytes)
}

fn classify_hardware_bottleneck(snap &HardwareResourceSnapshot) HardwareBottleneckKind {
	return sys.classify_hardware_bottleneck(snap)
}

fn test_parse_proc_meminfo_valid_and_fail_closed() {
	valid := 'MemTotal:       65536000 kB\nMemFree:        12000000 kB\nMemAvailable:   32768000 kB\nSwapTotal:       8192000 kB\nSwapFree:        4096000 kB\n'
	m := parse_proc_meminfo(valid)
	assert m.ok
	assert m.total_bytes == u64(65536000) * 1024
	assert m.available_bytes == u64(32768000) * 1024
	assert m.free_bytes == u64(12000000) * 1024
	assert m.swap_total_bytes == u64(8192000) * 1024
	assert m.swap_free_bytes == u64(4096000) * 1024

	// Missing MemAvailable must fail closed (ok == false).
	no_avail := 'MemTotal:       65536000 kB\nMemFree:        12000000 kB\n'
	m_no_avail := parse_proc_meminfo(no_avail)
	assert !m_no_avail.ok

	// Zero MemAvailable must fail closed.
	zero_avail := 'MemTotal:       65536000 kB\nMemAvailable:          0 kB\n'
	m_zero := parse_proc_meminfo(zero_avail)
	assert !m_zero.ok

	// Corrupt / empty meminfo must fail closed.
	assert !parse_proc_meminfo('').ok
	assert !parse_proc_meminfo('MemTotal: not_a_number\nMemAvailable: ???\n').ok
}

fn test_cgroup_v2_and_v1_nested_slice_resolution_and_clamping() {
	// Path parsing for v2 and v1 (including traversal rejection).
	assert parse_cgroup_v2_path('0::/user.slice/user-1000.slice/session-2.scope\n') == 'user.slice/user-1000.slice/session-2.scope'
	assert parse_cgroup_v2_path('0::/\n') == ''
	assert parse_cgroup_v2_path('0::/../../etc/passwd\n') == ''
	assert parse_cgroup_v1_memory_path('6:cpu,memory:/kubepods/burstable/pod123\n') == 'kubepods/burstable/pod123'
	assert parse_cgroup_v1_memory_path('4:memory:/docker/abc\n') == 'docker/abc'

	// Create a synthetic nested cgroup v2 hierarchy where parent slice has a tighter
	// limit than the leaf ('max') and verify tightest-ancestor resolution.
	tmp_root := os.join_path(os.temp_dir(), 'esv_cg_test_${os.getpid()}')
	os.rmdir_all(tmp_root) or {}
	leaf_dir := os.join_path(tmp_root, 'user.slice', 'app.service')
	os.mkdir_all(leaf_dir) or { panic('mkdir_all failed: ${err}') }
	defer {
		os.rmdir_all(tmp_root) or {}
	}
	parent_dir := os.join_path(tmp_root, 'user.slice')
	os.write_file(os.join_path(parent_dir, 'memory.max'), '17179869184\n') or { panic(err) } // 16 GiB
	os.write_file(os.join_path(parent_dir, 'memory.current'), '4294967296\n') or { panic(err) } // 4 GiB
	os.write_file(os.join_path(leaf_dir, 'memory.max'), 'max\n') or { panic(err) }
	os.write_file(os.join_path(leaf_dir, 'memory.current'), '1073741824\n') or { panic(err) }

	cg_v2 := read_cgroup_mem_for_root('0::/user.slice/app.service\n', tmp_root)
	assert cg_v2.active
	assert cg_v2.limit_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg_v2.current_bytes == u64(4) * 1024 * 1024 * 1024
	assert cg_v2.available_bytes == u64(12) * 1024 * 1024 * 1024

	// Verify effective_available clamps to min(mem_avail, cgroup_avail).
	host_avail := u64(64) * 1024 * 1024 * 1024
	eff := compute_effective_available(host_avail, cg_v2, 0, 0, 0)
	assert eff == u64(12) * 1024 * 1024 * 1024

	// Verify configured_limit_bytes caps effective_available further.
	eff_capped := compute_effective_available(host_avail, cg_v2, u64(8) * 1024 * 1024 * 1024,
		u64(2) * 1024 * 1024 * 1024, 0)
	assert eff_capped == u64(6) * 1024 * 1024 * 1024

	// Cgroup v1 fallback when v2 is absent.
	v1_leaf := os.join_path(tmp_root, 'memory', 'docker', 'cid1')
	os.mkdir_all(v1_leaf) or { panic(err) }
	os.write_file(os.join_path(v1_leaf, 'memory.limit_in_bytes'), '8589934592\n') or { panic(err) } // 8 GiB
	os.write_file(os.join_path(v1_leaf, 'memory.usage_in_bytes'), '2147483648\n') or { panic(err) } // 2 GiB
	cg_v1 := read_cgroup_mem_for_root('4:memory:/docker/cid1\n', tmp_root)
	assert cg_v1.active
	assert cg_v1.limit_bytes == u64(8) * 1024 * 1024 * 1024
	assert cg_v1.available_bytes == u64(6) * 1024 * 1024 * 1024

	// Cgroup v2 inactive_file credit: 16 GiB limit, 4 GiB current, 1 GiB inactive_file -> 13 GiB available.
	os.write_file(os.join_path(parent_dir, 'memory.stat'), 'anon 3221225472\ninactive_file 1073741824\nactive_file 0\n') or {
		panic(err)
	}
	cg_v2_reclaim := read_cgroup_mem_for_root('0::/user.slice/app.service\n', tmp_root)
	assert cg_v2_reclaim.available_bytes == u64(13) * 1024 * 1024 * 1024

	// Cgroup v1 total_inactive_file credit: 8 GiB limit, 2 GiB usage, 512 MiB reclaimable -> 6.5 GiB available.
	os.write_file(os.join_path(v1_leaf, 'memory.stat'), 'total_inactive_file 536870912\ninactive_file 1048576\n') or {
		panic(err)
	}
	cg_v1_reclaim := read_cgroup_mem_for_root('4:memory:/docker/cid1\n', tmp_root)
	assert cg_v1_reclaim.available_bytes == u64(6) * 1024 * 1024 * 1024 + u64(536870912)

	// Malformed memory.stat fails closed to 0 reclaimable credit; oversized value saturates at limit.
	os.write_file(os.join_path(parent_dir, 'memory.stat'), 'inactive_file not_a_number\n') or {
		panic(err)
	}
	assert read_cgroup_mem_for_root('0::/user.slice/app.service\n', tmp_root).available_bytes == u64(12) * 1024 * 1024 * 1024
	os.write_file(os.join_path(parent_dir, 'memory.stat'), 'inactive_file 999999999999999\n') or {
		panic(err)
	}
	assert read_cgroup_mem_for_root('0::/user.slice/app.service\n', tmp_root).available_bytes == u64(16) * 1024 * 1024 * 1024

	// Cgroup v2 memory.high < memory.max, memory.high="max", and nested slice memory.high.
	os.rm(os.join_path(parent_dir, 'memory.stat')) or {}
	os.write_file(os.join_path(parent_dir, 'memory.high'), '12884901888\n') or { panic(err) } // 12 GiB
	os.write_file(os.join_path(parent_dir, 'memory.swap.max'), '4294967296\n') or { panic(err) } // 4 GiB
	os.write_file(os.join_path(leaf_dir, 'memory.high'), 'max\n') or { panic(err) }
	cg_hi := read_cgroup_mem_for_root('0::/user.slice/app.service\n', tmp_root)
	assert cg_hi.active
	assert cg_hi.high_bytes == u64(12) * 1024 * 1024 * 1024
	assert cg_hi.max_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg_hi.limit_bytes == u64(12) * 1024 * 1024 * 1024
	assert cg_hi.swap_limit_bytes == u64(4) * 1024 * 1024 * 1024
	assert cg_hi.available_bytes == u64(8) * 1024 * 1024 * 1024

	os.write_file(os.join_path(leaf_dir, 'memory.high'), '9663676416\n') or { panic(err) } // 9 GiB
	cg_leaf_hi := read_cgroup_mem_for_root('0::/user.slice/app.service\n', tmp_root)
	assert cg_leaf_hi.active
	assert cg_leaf_hi.high_bytes == u64(9) * 1024 * 1024 * 1024
	assert cg_leaf_hi.max_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg_leaf_hi.limit_bytes == u64(9) * 1024 * 1024 * 1024
	assert cg_leaf_hi.available_bytes == u64(8) * 1024 * 1024 * 1024

	os.write_file(os.join_path(parent_dir, 'memory.high'), 'max\n') or { panic(err) }
	os.write_file(os.join_path(leaf_dir, 'memory.high'), 'max\n') or { panic(err) }
	cg_max_only := read_cgroup_mem_for_root('0::/user.slice/app.service\n', tmp_root)
	assert cg_max_only.high_bytes == 0
	assert cg_max_only.max_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg_max_only.limit_bytes == u64(16) * 1024 * 1024 * 1024
}

fn test_psi_parsing_and_bottleneck_classification() {
	psi_raw := 'some avg10=12.50 avg60=8.00 avg300=4.00 total=123456\nfull avg10=3.25 avg60=1.00 avg300=0.50 total=7890\n'
	p := parse_psi_line(psi_raw)
	assert p.available
	assert p.some_avg10 > 12.49 && p.some_avg10 < 12.51
	assert p.full_avg10 > 3.24 && p.full_avg10 < 3.26
	assert !parse_psi_line('').available

	healthy := HardwareResourceSnapshot{
		host_ram_total_bytes:    u64(64) << 30
		allocatable_bytes:       u64(32) << 30
		meminfo_ok:              true
		host_ram_headroom_ratio: 0.50
		gpu_vram_total_bytes:    u64(24) << 30
		gpu_vram_free_bytes:     u64(12) << 30
		gpu_vram_headroom_ratio: 0.50
		disk_total_bytes:        u64(1000) << 30
		disk_free_bytes:         u64(500) << 30
		cpu_cores:               16
		load_avg_1m:             2.0
	}
	assert classify_hardware_bottleneck(&healthy) == .none
	assert classify_hardware_bottleneck(&HardwareResourceSnapshot{
		...healthy
		meminfo_ok: false
	}) == .host_ram
	assert classify_hardware_bottleneck(&HardwareResourceSnapshot{
		...healthy
		allocatable_bytes: 0
	}) == .host_ram
	// Transient moderate PSI with healthy headroom does not trigger memory_pressure.
	assert classify_hardware_bottleneck(&HardwareResourceSnapshot{
		...healthy
		reserve_headroom_bytes: u64(2) << 30
		psi_memory:             PsiPressure{
			some_avg10: 30.0
			some_avg60: 0.0
			full_avg10: 12.0
			available:  true
		}
	}) == .none
	// Branch 1: full_avg10 >= 20.0 triggers memory_pressure.
	assert classify_hardware_bottleneck(&HardwareResourceSnapshot{
		...healthy
		psi_memory: PsiPressure{
			full_avg10: 20.0
			available:  true
		}
	}) == .memory_pressure
	// Branch 2: some_avg10 >= 35.0 && some_avg60 >= 20.0 triggers memory_pressure.
	assert classify_hardware_bottleneck(&HardwareResourceSnapshot{
		...healthy
		reserve_headroom_bytes: u64(2) << 30
		psi_memory:             PsiPressure{
			some_avg10: 35.0
			some_avg60: 20.0
			available:  true
		}
	}) == .memory_pressure
	// Branch 3: some_avg10 >= 35.0 && allocatable_bytes < 2 * reserve_headroom_bytes triggers memory_pressure.
	assert classify_hardware_bottleneck(&HardwareResourceSnapshot{
		...healthy
		reserve_headroom_bytes: u64(2) << 30
		allocatable_bytes:      (u64(4) << 30) - 1
		psi_memory:             PsiPressure{
			some_avg10: 35.0
			some_avg60: 0.0
			available:  true
		}
	}) == .memory_pressure
	assert classify_hardware_bottleneck(&HardwareResourceSnapshot{
		...healthy
		gpu_vram_headroom_ratio: 0.04
	}) == .gpu_vram
	assert classify_hardware_bottleneck(&HardwareResourceSnapshot{
		...healthy
		disk_free_bytes: u64(20) << 30
	}) == .disk_space
	assert classify_hardware_bottleneck(&HardwareResourceSnapshot{
		...healthy
		psi_io: PsiPressure{
			some_avg10: 35.0
			full_avg10: 18.0
			available:  true
		}
	}) == .io_pressure
	assert classify_hardware_bottleneck(&HardwareResourceSnapshot{
		...healthy
		psi_cpu: PsiPressure{
			some_avg10: 45.0
			available:  true
		}
	}) == .cpu_pressure
}

fn test_guard_host_ram_alloc_and_cumulative_reservations() {
	configure_host_ram_guard(2048, 0)
	defer {
		configure_host_ram_guard(2048, 0)
	}
	// Zero-byte allocation always passes cleanly.
	guard_host_ram_alloc(0, 'test.zero') or { panic('0-byte guard failed: ${err}') }

	// Small allocation within headroom passes cleanly.
	guard_host_ram_alloc(4096, 'test.small') or { panic('4 KiB guard failed: ${err}') }

	// Impossible 1 PiB allocation must fail closed and increment denials_total.
	denials_before, _, reserve_b := host_ram_guard_stats()
	assert reserve_b == u64(2048) * 1024 * 1024
	if _ := guard_host_ram_alloc(u64(1) << 50, 'test.impossible_1pib') {
		assert false, 'expected 1 PiB allocation to be denied fail-closed'
	}
	denials_after, _, _ := host_ram_guard_stats()
	assert denials_after == denials_before + 1

	// Cumulative reservation race check: two 60% reservations cannot both succeed.
	snap := probe_hardware_resources('/')
	assert snap.meminfo_ok
	assert snap.allocatable_bytes > 1024 * 1024
	sixty_pct := (snap.allocatable_bytes * 60) / 100
	res1 := reserve_host_ram(sixty_pct, 'test.concurrent_a') or {
		panic('first 60% reservation should succeed: ${err}')
	}
	assert res1 == sixty_pct
	_, inflight_mid, _ := host_ram_guard_stats()
	assert inflight_mid >= sixty_pct
	if _ := reserve_host_ram(sixty_pct, 'test.concurrent_b') {
		release_host_ram_reservation(res1)
		assert false, 'second concurrent 60% reservation must be denied'
	}
	release_host_ram_reservation(res1)
	_, inflight_end, _ := host_ram_guard_stats()
	assert inflight_end == 0

	// After release, the second 60% reservation succeeds.
	res2 := reserve_host_ram(sixty_pct, 'test.concurrent_b_retry') or {
		panic('reservation after release should succeed: ${err}')
	}
	release_host_ram_reservation(res2)
}

fn test_clamp_host_ram_budget_and_live_probe() {
	configure_host_ram_guard(2048, 0)
	defer {
		configure_host_ram_guard(2048, 0)
	}
	hw := probe_hardware_resources('/')
	assert hw.meminfo_ok
	assert hw.host_ram_total_bytes > 0
	assert hw.host_ram_available_bytes > 0
	assert hw.cpu_cores > 0
	assert hw.disk_total_bytes > 0
	assert hw.disk_free_bytes > 0

	// Oversized budget (1 PiB) is safely clamped to <= allocatable_bytes.
	clamped := clamp_host_ram_budget_bytes(u64(1) << 50, 'test.oversized_budget') or {
		panic('clamp_host_ram_budget_bytes failed: ${err}')
	}
	assert clamped > 0
	assert clamped <= hw.effective_available_bytes

	// Small budget (1 MiB) is preserved intact.
	small_req := u64(1024 * 1024)
	kept := clamp_host_ram_budget_bytes(small_req, 'test.small_budget') or {
		panic('clamp small budget failed: ${err}')
	}
	assert kept == small_req
}

fn test_saturating_and_checked_unit_conversions() {
	// saturating_sub_u64 boundaries: strictly greater, equal, and strictly less.
	assert saturating_sub_u64(10, 3) == 7
	assert saturating_sub_u64(10, 10) == 0
	assert saturating_sub_u64(3, 10) == 0
	assert saturating_sub_u64(0, 0) == 0
	assert saturating_sub_u64(max_u64_val, 1) == max_u64_val - 1

	// saturating_add_u64 boundaries: zero identity, below max, exact max_u64_val, and overflow by 1.
	assert saturating_add_u64(5, 0) == 5
	assert saturating_add_u64(0, 5) == 5
	assert saturating_add_u64(100, 23) == 123
	assert saturating_add_u64(max_u64_val - 5, 4) == max_u64_val - 1
	assert saturating_add_u64(max_u64_val - 5, 5) == max_u64_val
	assert saturating_add_u64(max_u64_val - 5, 6) == max_u64_val
	assert saturating_add_u64(max_u64_val, 0) == max_u64_val
	assert saturating_add_u64(max_u64_val, 1) == max_u64_val

	// checked_kib_to_bytes boundaries: zero, exact max non-overflow, and overflow by 1.
	assert checked_kib_to_bytes(0) == 0
	assert checked_kib_to_bytes(4) == 4096
	max_safe_kib := max_u64_val / 1024
	assert checked_kib_to_bytes(max_safe_kib) == max_safe_kib * 1024
	assert checked_kib_to_bytes(max_safe_kib + 1) == max_u64_val

	// checked_mib_to_bytes boundaries: negative, zero, and positive.
	assert checked_mib_to_bytes(-1) == 0
	assert checked_mib_to_bytes(0) == 0
	assert checked_mib_to_bytes(2) == u64(2) * 1024 * 1024
}

fn test_process_rss_and_host_gc_unmap() {
	rss := sys.read_process_rss_bytes()
	assert rss > 0, 'read_process_rss_bytes() must return positive VmRSS on Linux'

	hw := probe_hardware_resources('/')
	assert hw.process_rss_bytes > 0, 'HardwareResourceSnapshot.process_rss_bytes must be populated'

	sys.configure_host_gc_hygiene()
	mut g := g_host_ram_guard
	g.mu.lock()
	configured_first := g.gc_hygiene_configured
	g.mu.unlock()
	assert configured_first, 'configure_host_gc_hygiene() must set gc_hygiene_configured'
	// Idempotent second call must also succeed cleanly and preserve state.
	sys.configure_host_gc_hygiene()
	g.mu.lock()
	configured_second := g.gc_hygiene_configured
	g.mu.unlock()
	assert configured_second

	rss_after := sys.trigger_host_gc_unmap()
	assert rss_after > 0, 'trigger_host_gc_unmap() must execute cleanly and report live RSS'
	assert event_query(unsafe { nil }) == 0

	// Regression check: repeated 4 MiB allocations interspersed with GC unmap
	// must not trigger Boehm GC_alloc_large retry exhaustion.
	for i in 0 .. 8 {
		mut chunk := []f32{len: 1_048_576}
		chunk[0] = f32(i + 1)
		chunk[chunk.len - 1] = f32(i + 2)
		assert chunk[0] == f32(i + 1) && chunk[chunk.len - 1] == f32(i + 2)
		rss_iter := sys.trigger_host_gc_unmap()
		assert rss_iter > 0, 'trigger_host_gc_unmap() iteration ${i} must report live RSS'
	}

	// Verify pinned allocation tracking, overwrite replacement, and cleanup.
	fake_p1 := unsafe { voidptr(u64(0x100000)) }
	fake_p2 := unsafe { voidptr(u64(0x200000)) }
	g.mu.lock()
	base_pinned := g.pinned_live_bytes
	g.mu.unlock()
	track_pinned_alloc(fake_p1, 4096)
	track_pinned_alloc(fake_p2, 8192)
	track_pinned_alloc(fake_p1, 16384) // overwrite p1: net delta +12288
	hw_pinned := probe_hardware_resources('/')
	assert hw_pinned.pinned_live_bytes == base_pinned + 24576
	track_pinned_free(fake_p1)
	track_pinned_free(fake_p2)
	track_pinned_free(unsafe { nil })
	g.mu.lock()
	end_pinned := g.pinned_live_bytes
	g.mu.unlock()
	assert end_pinned == base_pinned

	usage := sys.read_host_gc_usage()
	$if gcboehm ? {
		assert usage.heap_bytes > 0
	}
	cached1 := sys.probe_hardware_resources_cached('/', 60_000)
	cached2 := sys.probe_hardware_resources_cached('/', 60_000)
	assert cached1.meminfo_ok && cached2.meminfo_ok
	assert cached1.host_ram_total_bytes == cached2.host_ram_total_bytes
	assert cached1.process_rss_bytes == cached2.process_rss_bytes
}

fn test_parse_cuda_rc_and_read_fault_log_boundaries() {
	assert parse_cuda_rc_from_err('cuda failed rc=10') == 10
	assert parse_cuda_rc_from_err('cuda ok rc=0') == 0
	assert parse_cuda_rc_from_err('cuda failed rc=-1') == -1
	assert parse_cuda_rc_from_err('cuda error illegal_address') == 700
	assert parse_cuda_rc_from_err('ecc_uncorrectable') == 714
	assert parse_cuda_rc_from_err('device_lost') == 100
	assert parse_cuda_rc_from_err('out of memory') == 2
	assert parse_cuda_rc_from_err('unclassified failure') == -1
	assert read_fault_log('').len == 0
	assert read_fault_log('/nonexistent/esv_fault_log_check.jsonl').len == 0
	assert classify_cuda_rc(0) == .healthy
	assert classify_cuda_rc(2) == .oom_transient
	assert classify_cuda_rc(700) == .sticky_fault
	assert classify_cuda_rc(999) == .sticky_fault
	assert classify_cuda_rc(42) == .unknown

	// new_gpu_health_probe clamping boundaries.
	p_def := new_gpu_health_probe(0, -1, false, '')
	assert p_def.interval_s == 5 && p_def.stall_timeout_s == 0 && !p_def.exit_on_dead
	p_one := new_gpu_health_probe(1, 0, true, '')
	assert p_one.interval_s == 1 && p_one.stall_timeout_s == 0 && p_one.exit_on_dead
	mut p := new_gpu_health_probe(10, 30, false, '')
	assert p.interval_s == 10 && p.stall_timeout_s == 30

	// append_fault_log empty path no-op + nested dir creation + read_fault_log round-trip.
	tmp_dir := os.join_path(os.temp_dir(), 'esv_hrg_fault_${os.getpid()}')
	defer {
		os.rmdir_all(tmp_dir) or {
			eprintln('[hardware_resource_guard_test] warning: rmdir_all(${tmp_dir}) failed: ${err}')
		}
	}
	nested_log := os.join_path(tmp_dir, 'sub', 'faults.jsonl')
	entry := FaultLogEntry{
		ts_unix_ms: 1000
		pid:        42
		kind:       'gpu_stall'
		cuda_rc:    0
		detail:     'test_detail'
		action:     'warn_stall'
	}
	append_fault_log('', entry) or { assert false, 'empty path must no-op: ${err}' }
	append_fault_log(nested_log, entry) or { assert false, 'nested append failed: ${err}' }
	lines := read_fault_log(nested_log)
	assert lines.len == 1 && lines[0].contains('test_detail')

	// check_stall_at, check_stall_should_log_at, record_activity, and observe_cuda_rc.
	p.fault_log_path = nested_log
	p.set_active_requests(2)
	base_ns := i64(1_000_000_000_000)
	p.set_activity_ns(base_ns)
	assert !p.check_stall_at(base_ns + i64(29) * 1_000_000_000)
	should_1, el_1, act_1 := p.check_stall_should_log_at(base_ns + i64(30) * 1_000_000_000)
	assert should_1 && el_1 >= 30.0 && act_1 == 2
	should_2, _, _ := p.check_stall_should_log_at(base_ns + i64(45) * 1_000_000_000)
	assert !should_2
	should_3, _, _ := p.check_stall_should_log_at(base_ns + i64(60) * 1_000_000_000)
	assert should_3
	p.record_activity()
	assert p.status == .healthy
	should_healthy, _, _ := p.check_stall_should_log()
	assert !should_healthy
	assert p.observe_cuda_rc(2, 'oom_ctx') == .oom_transient
	assert p.observe_cuda_rc(0, 'ok_ctx') == .healthy
	assert p.observe_cuda_rc(700, 'fatal_ctx') == .sticky_fault
	assert p.observe_cuda_rc(0, 'still_sticky') == .sticky_fault
}

fn test_gpu_health_check_stall_fatal_at_thresholds_and_guards() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_gpu_health_stall_fatal_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	fault_log := os.join_path(tmp_dir, 'faults.jsonl')
	sec_ns := i64(1_000_000_000)
	base_ns := i64(10_000) * sec_ns

	// stall_timeout_s=120 -> stall_fatal_s = max(180, 360) = 360s.
	mut p := new_gpu_health_probe(5, 120, true, fault_log)
	p.set_active_requests(41)
	p.set_activity_ns(base_ns)
	f_warn1, el_w1, act_w1 := p.check_stall_fatal_at(base_ns + 120 * sec_ns)
	assert !f_warn1 && el_w1 >= 119.9 && act_w1 == 41
	f_warn2, el_w2, act_w2 := p.check_stall_fatal_at(base_ns + 359 * sec_ns)
	assert !f_warn2 && el_w2 >= 358.9 && act_w2 == 41
	assert read_fault_log(fault_log).len == 0

	// Reaching 360s with exit_on_dead=true and active_requests>0 returns fatal and rate-limits log to once per stall episode.
	f_hit, el_hit, act_hit := p.check_stall_fatal_at(base_ns + 360 * sec_ns)
	assert f_hit && el_hit >= 359.9 && act_hit == 41
	assert p.snapshot().status == .stalled
	assert p.snapshot().stall_count == 1
	f_hit2, el_hit2, act_hit2 := p.check_stall_fatal_at(base_ns + 370 * sec_ns)
	assert f_hit2 && el_hit2 >= 369.9 && act_hit2 == 41
	lines := read_fault_log(fault_log)
	assert lines.len == 1 && lines[0].contains('"kind":"gpu_stall_fatal"') && lines[0].contains('"action":"exit_on_stall_fatal"')

	// tick_if_due exercises probe_now() + check_stall_at() when due.
	p.last_probe_ns = base_ns - 10 * sec_ns
	before_probes := p.snapshot().probe_count
	snap_tick := p.tick_if_due(base_ns + 120 * sec_ns)
	assert snap_tick.probe_count == before_probes + 1

	// Progress resets stall timer, status, and fatal-log rate limit cleanly.
	p.record_activity()
	assert p.snapshot().status == .healthy
	assert p.last_stall_fatal_log_ns == 0
	f_reset, el_reset, _ := p.check_stall_fatal_at(p.snapshot().last_activity_ns + 5 * sec_ns)
	assert !f_reset && el_reset < 10.0

	// A new stall episode after record_activity logs gpu_stall_fatal once more.
	p.set_activity_ns(base_ns)
	f_rehit, _, _ := p.check_stall_fatal_at(base_ns + 361 * sec_ns)
	assert f_rehit
	assert read_fault_log(fault_log).len == 2

	// stall_timeout_s=30 -> stall_fatal_s = max(180, 90) = 180s floor.
	mut p_floor := new_gpu_health_probe(5, 30, true, '')
	p_floor.set_active_requests(3)
	p_floor.set_activity_ns(base_ns)
	f_fl1, _, _ := p_floor.check_stall_fatal_at(base_ns + 179 * sec_ns)
	assert !f_fl1
	f_fl2, el_fl2, act_fl2 := p_floor.check_stall_fatal_at(base_ns + 180 * sec_ns)
	assert f_fl2 && el_fl2 >= 179.9 && act_fl2 == 3

	// exit_on_dead=false never exits fatally even well past stall_fatal_s.
	mut p_noexit := new_gpu_health_probe(5, 60, false, fault_log)
	p_noexit.set_active_requests(41)
	p_noexit.set_activity_ns(base_ns)
	f_ne, el_ne, act_ne := p_noexit.check_stall_fatal_at(base_ns + 600 * sec_ns)
	assert !f_ne && el_ne >= 599.9 && act_ne == 41
	assert read_fault_log(fault_log).len == 2

	// Zero active requests, zero stall_timeout_s, negative elapsed, negative timestamp overflow, sticky_fault, and huge timeout.
	p_floor.set_active_requests(0)
	f_zero_req, _, _ := p_floor.check_stall_fatal_at(base_ns + 500 * sec_ns)
	assert !f_zero_req
	mut p_disabled := new_gpu_health_probe(5, 0, true, '')
	p_disabled.set_active_requests(4)
	p_disabled.set_activity_ns(base_ns)
	f_dis, _, _ := p_disabled.check_stall_fatal_at(base_ns + 9999 * sec_ns)
	assert !f_dis
	// Restore active_requests and activity_ns before f_neg so elapsed_ns < 0 is actually tested.
	p_floor.set_active_requests(2)
	p_floor.set_activity_ns(base_ns)
	f_neg, _, _ := p_floor.check_stall_fatal_at(base_ns - 10 * sec_ns)
	assert !f_neg
	// Negative last_activity_ns overflow-free unsigned difference across max_i64 - 101, -100, and max_i64.
	p_floor.set_active_requests(2)
	p_floor.set_activity_ns(i64(-100))
	f_ovf_lo, el_ovf_lo, act_ovf_lo := p_floor.check_stall_fatal_at(i64(0x7fffffffffffffff) - 101)
	assert f_ovf_lo && el_ovf_lo > 9.2e9 && act_ovf_lo == 2
	f_ovf_eq, el_ovf_eq, act_ovf_eq := p_floor.check_stall_fatal_at(i64(0x7fffffffffffffff) - 100)
	assert f_ovf_eq && el_ovf_eq > 9.2e9 && act_ovf_eq == 2
	f_ovf, el_ovf, act_ovf := p_floor.check_stall_fatal_at(i64(0x7fffffffffffffff))
	assert f_ovf && el_ovf >= f64(u64(0x7fffffffffffffff) + u64(100)) / 1e9 - 1.0 && act_ovf == 2
	// Restore active_requests and activity_ns before f_sticky so sticky_fault branch is actually tested.
	p_floor.record_activity()
	p_floor.set_active_requests(2)
	p_floor.set_activity_ns(base_ns)
	_ = p_floor.observe_cuda_rc(700, 'sticky')
	f_sticky, _, _ := p_floor.check_stall_fatal_at(base_ns + 900 * sec_ns)
	assert !f_sticky
	mut p_huge := new_gpu_health_probe(5, 2_000_000_000, true, '')
	p_huge.set_active_requests(2)
	p_huge.set_activity_ns(base_ns)
	f_huge, _, _ := p_huge.check_stall_fatal_at(base_ns + 900 * sec_ns)
	assert !f_huge
}
