// Scope: Unit and sabotage tests for host/GPU resource baseline invariance helpers.
// Targets: parse_proc_status_i64, capture_resource_snapshot, check_resource_invariance, assert_resource_invariance.
// Invariants: stable/shrinking snapshots pass; RSS/Thread/FD growth and free-VRAM drops fail loudly (non-inverted).
module contracts

fn test_parse_proc_status_fields() {
	sample := 'Name:\tengine\nVmRSS:\t  123456 kB\nThreads:\t8\n'
	assert parse_proc_status_i64(sample, 'VmRSS:')! == 123456
	assert parse_proc_status_i64(sample, 'Threads:')! == 8
	if _ := parse_proc_status_i64(sample, 'Missing:') {
		assert false, 'expected missing key error'
	}
}

fn test_capture_resource_snapshot_live() {
	before := capture_resource_snapshot(false)!
	assert before.vm_rss_kb > 0
	assert before.threads >= 1
	assert before.open_fds >= 3
	assert !before.has_gpu
	after := capture_resource_snapshot(false)!
	limits := ResourceLimits{
		max_rss_growth_kb:   16384
		max_thread_growth:   4
		max_fd_growth:       4
		max_vram_drop_bytes: 1024 * 1024
	}
	assert_resource_invariance(before, after, limits, 'live_host_baseline')

	// L0 contracts does not import cuda: include_gpu=true without injected probe must fail closed.
	mut no_probe_err := false
	_ = capture_resource_snapshot(true) or {
		no_probe_err = err.msg().contains('GpuMemProbe')
		ResourceSnapshot{}
	}
	assert no_probe_err

	// Injected probe path captures GPU memory cleanly and propagates probe errors.
	ok_snap := capture_resource_snapshot_with_probe(true, fn () !(bool, u64, u64) {
		return true, u64(1024), u64(4096)
	})!
	assert ok_snap.has_gpu && ok_snap.gpu_free_bytes == 1024 && ok_snap.gpu_total_bytes == 4096

	mut probe_err := false
	_ = capture_resource_snapshot_with_probe(true, fn () !(bool, u64, u64) {
		return error('injected gpu query failure')
	}) or {
		probe_err = err.msg().contains('gpu_mem_probe failed')
		ResourceSnapshot{}
	}
	assert probe_err
}

fn test_resource_invariance_stable_and_shrinking_pass() {
	before := ResourceSnapshot{
		vm_rss_kb:       50000
		threads:         6
		open_fds:        20
		gpu_free_bytes:  20_000_000_000
		gpu_total_bytes: 24_000_000_000
		has_gpu:         true
	}
	after := ResourceSnapshot{
		vm_rss_kb:       49500
		threads:         5
		open_fds:        19
		gpu_free_bytes:  20_500_000_000 // More free VRAM after teardown MUST pass.
		gpu_total_bytes: 24_000_000_000
		has_gpu:         true
	}
	delta := check_resource_invariance(before, after, ResourceLimits{}, 'shrink_pass')!
	assert delta.rss_growth_kb == -500
	assert delta.thread_growth == -1
	assert delta.fd_growth == -1
	assert delta.vram_drop_bytes == -500_000_000
}

fn test_resource_invariance_sabotage_rss_thread_fd_vram() {
	base := ResourceSnapshot{
		vm_rss_kb:       100000
		threads:         4
		open_fds:        16
		gpu_free_bytes:  10_000_000_000
		gpu_total_bytes: 24_000_000_000
		has_gpu:         true
	}
	limits := ResourceLimits{
		max_rss_growth_kb:   1024
		max_thread_growth:   0
		max_fd_growth:       0
		max_vram_drop_bytes: 1024 * 1024
	}

	// Sabotage 1: RSS growth beyond limit.
	mut rss_leak := base
	rss_leak = ResourceSnapshot{
		...base
		vm_rss_kb: base.vm_rss_kb + 4096
	}
	if _ := check_resource_invariance(base, rss_leak, limits, 'sabotage_rss') {
		assert false, 'expected VmRSS growth failure'
	} else {
		assert err.msg().contains('VmRSS grew 4096 kB')
	}

	// Sabotage 2: Thread leak.
	thread_leak := ResourceSnapshot{
		...base
		threads: base.threads + 1
	}
	if _ := check_resource_invariance(base, thread_leak, limits, 'sabotage_threads') {
		assert false, 'expected Threads growth failure'
	} else {
		assert err.msg().contains('Threads grew 1')
	}

	// Sabotage 3: FD leak.
	fd_leak := ResourceSnapshot{
		...base
		open_fds: base.open_fds + 2
	}
	if _ := check_resource_invariance(base, fd_leak, limits, 'sabotage_fds') {
		assert false, 'expected open_fds growth failure'
	} else {
		assert err.msg().contains('open_fds grew 2')
	}

	// Sabotage 4: Free VRAM DROP (leak) MUST fail (non-inverted check).
	vram_leak := ResourceSnapshot{
		...base
		gpu_free_bytes: base.gpu_free_bytes - (2 * 1024 * 1024)
	}
	if _ := check_resource_invariance(base, vram_leak, limits, 'sabotage_vram') {
		assert false, 'expected GPU free VRAM drop failure'
	} else {
		assert err.msg().contains('GPU free VRAM dropped')
	}

	// Sabotage 5: Mismatched has_gpu flag fails closed.
	gpu_mismatch := ResourceSnapshot{
		...base
		has_gpu: false
	}
	if _ := check_resource_invariance(base, gpu_mismatch, limits, 'sabotage_has_gpu') {
		assert false, 'expected has_gpu mismatch failure'
	} else {
		assert err.msg().contains('has_gpu mismatch')
	}
}

fn test_compute_resource_delta_vram_drop_gain_and_no_gpu() {
	b := ResourceSnapshot{
		vm_rss_kb:      1024
		threads:        4
		open_fds:       10
		gpu_free_bytes: 5000
		has_gpu:        true
	}
	a_drop := ResourceSnapshot{
		vm_rss_kb:      2048
		threads:        6
		open_fds:       9
		gpu_free_bytes: 3000
		has_gpu:        true
	}
	d1 := compute_resource_delta(b, a_drop)
	assert d1.rss_growth_kb == 1024
	assert d1.thread_growth == 2
	assert d1.fd_growth == -1
	assert d1.vram_drop_bytes == 2000

	a_gain := ResourceSnapshot{
		...a_drop
		gpu_free_bytes: 7500
	}
	d2 := compute_resource_delta(b, a_gain)
	assert d2.vram_drop_bytes == -2500

	a_no_gpu := ResourceSnapshot{
		...a_drop
		has_gpu: false
	}
	d3 := compute_resource_delta(b, a_no_gpu)
	assert d3.vram_drop_bytes == 0
}
