// Scope: Unit tests for Linux sysfs CPU/CCD topology discovery and affinity integration.
// Targets: parse_cpu_topology_from_dir, discover_cpu_topology, parse_cpulist, plan_cpu_affinity.
// Invariants: dual-CCD 2x8C/16T SMT sibling grouping matches shared L3 domains; missing,
//             offline, and malformed sysfs entries fail gracefully without panics or collisions.
module policy

import os
import time

fn write_sysfs_file(path string, content string) {
	os.mkdir_all(os.dir(path)) or { panic('mkdir failed for ${path}: ${err}') }
	os.write_file(path, content) or { panic('write failed for ${path}: ${err}') }
}

fn new_sysfs_fixture_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'esv_cpu_topo_${tag}_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(dir) or { panic('mkdir fixture failed: ${err}') }
	return dir
}

fn write_fixture_cpu(root string, cpu_id int, pkg_id int, core_id int, l3_list string, online string) {
	cdir := os.join_path(root, 'cpu${cpu_id}')
	write_sysfs_file(os.join_path(cdir, 'topology', 'physical_package_id'), '${pkg_id}\n')
	write_sysfs_file(os.join_path(cdir, 'topology', 'core_id'), '${core_id}\n')
	if l3_list.len > 0 {
		write_sysfs_file(os.join_path(cdir, 'cache', 'index0', 'level'), '1\n')
		write_sysfs_file(os.join_path(cdir, 'cache', 'index0', 'shared_cpu_list'), '${cpu_id}\n')
		write_sysfs_file(os.join_path(cdir, 'cache', 'index3', 'level'), '3\n')
		write_sysfs_file(os.join_path(cdir, 'cache', 'index3', 'shared_cpu_list'), '${l3_list}\n')
	}
	if online.len > 0 {
		write_sysfs_file(os.join_path(cdir, 'online'), '${online}\n')
	}
}

fn test_parse_cpu_topology_dual_ccd_smt_and_affinity_plan() {
	root := new_sysfs_fixture_dir('dual_ccd')
	defer {
		os.rmdir_all(root) or {}
	}
	// Dual-CCD 2x8C/16T SMT layout: CCD0 = cpu0..7 + smt 16..23, CCD1 = cpu8..15 + smt 24..31.
	for c := 0; c < 8; c++ {
		write_fixture_cpu(root, c, 0, c, '0-7,16-23', if c == 0 { '' } else { '1' })
		write_fixture_cpu(root, c + 16, 0, c, '0-7,16-23', '1')
		write_fixture_cpu(root, c + 8, 0, c + 8, '8-15,24-31', '1')
		write_fixture_cpu(root, c + 24, 0, c + 8, '8-15,24-31', '1')
	}
	// Non-CPU sysfs directories must be ignored.
	write_sysfs_file(os.join_path(root, 'cpufreq', 'policy0'), 'schedutil\n')
	write_sysfs_file(os.join_path(root, 'cpuidle', 'current_driver'), 'acpi_idle\n')

	cores := parse_cpu_topology_from_dir(root)
	assert cores.len == 32
	for i := 0; i < 32; i++ {
		c := cores[i]
		assert c.cpu_id == i
		assert c.numa_node == 0
		assert c.is_p_core
		if i < 16 {
			assert !c.is_smt, 'primary cpu${i} must not be marked SMT'
			assert c.physical_id == i
		} else {
			assert c.is_smt, 'sibling cpu${i} must be marked SMT'
			assert c.physical_id == i - 16
		}
		want_l3 := if i < 8 || (i >= 16 && i < 24) { 0 } else { 1 }
		assert c.l3_domain == want_l3, 'cpu${i} l3_domain=${c.l3_domain} != ${want_l3}'
	}

	plan := plan_cpu_affinity(cores, 0, 1, 2, 1)
	assert plan.disjoint
	assert plan.owner_cpus.len == 1
	assert plan.owner_cpus[0] == 0
	assert plan.http_cpus == [1, 2]
	assert plan.background_cpus == [3]
}

fn test_parse_cpu_topology_missing_and_malformed_entries() {
	missing := os.join_path(os.temp_dir(), 'esv_nonexistent_sysfs_${os.getpid()}_999999')
	empty := parse_cpu_topology_from_dir(missing)
	assert empty.len == 0
	assert parse_cpu_topology_from_dir('').len == 0
	empty_plan := plan_cpu_affinity(empty, 0, 1, 2, 1)
	assert empty_plan.owner_cpus.len == 0
	assert empty_plan.disjoint

	root := new_sysfs_fixture_dir('malformed')
	defer {
		os.rmdir_all(root) or {}
	}
	// Non-numeric cpu dir, malformed core_id, offline CPU, malformed L3 list, and valid CPU with node1.
	write_sysfs_file(os.join_path(root, 'cpuX', 'topology', 'core_id'), '0\n')
	write_sysfs_file(os.join_path(root, 'cpu0', 'topology', 'physical_package_id'), '0\n')
	write_sysfs_file(os.join_path(root, 'cpu0', 'topology', 'core_id'), 'not_an_int\n')
	write_fixture_cpu(root, 1, 0, 1, '1', '0')
	write_fixture_cpu(root, 2, 0, 2, '9-2,bad', '1')
	write_fixture_cpu(root, 3, 1, 0, '3', '1')
	os.mkdir_all(os.join_path(root, 'cpu3', 'node1')) or { panic(err) }

	// Multi-package core_id collision check: pkg 0 core 0 vs pkg 1 core 0 get distinct physical_id.
	write_fixture_cpu(root, 4, 0, 0, '4', '1')
	write_fixture_cpu(root, 5, 0, 0, '4', '1')

	// Invalid online state fails closed; regular file node0 on cpu3 (pkg 1, dir node1) is ignored.
	write_fixture_cpu(root, 6, 0, 6, '6', 'bogus')
	write_sysfs_file(os.join_path(root, 'cpu3', 'node0'), 'not-a-dir\n')
	// Numeric cache index ordering: cpu2's index2 (L3='2') must beat index10 (L3='99')
	// so cpu2 does NOT collide with peer cpu8 whose L3 is '99'.
	write_sysfs_file(os.join_path(root, 'cpu2', 'cache', 'index10', 'level'), '3\n')
	write_sysfs_file(os.join_path(root, 'cpu2', 'cache', 'index10', 'shared_cpu_list'), '99\n')
	write_sysfs_file(os.join_path(root, 'cpu2', 'cache', 'index2', 'level'), '3\n')
	write_sysfs_file(os.join_path(root, 'cpu2', 'cache', 'index2', 'shared_cpu_list'), '2\n')
	write_fixture_cpu(root, 8, 0, 8, '99', '1')
	// Multi-package identical L3 shared_cpu_list must still produce distinct L3 domains.
	write_fixture_cpu(root, 7, 1, 7, '4', '1')

	cores := parse_cpu_topology_from_dir(root)
	assert cores.len == 6
	assert cores[0].cpu_id == 2
	assert cores[0].l3_domain == 0
	assert cores[1].cpu_id == 3
	assert cores[1].numa_node == 1
	assert cores[1].l3_domain == 1
	assert !cores[1].is_smt
	assert cores[2].cpu_id == 4
	assert !cores[2].is_smt
	assert cores[2].physical_id != cores[1].physical_id
	assert cores[3].cpu_id == 5
	assert cores[3].is_smt
	assert cores[3].physical_id == cores[2].physical_id
	assert cores[4].cpu_id == 7
	assert cores[4].l3_domain != cores[2].l3_domain
	assert cores[5].cpu_id == 8
	assert cores[0].l3_domain != cores[5].l3_domain

	// Hybrid cpu_capacity marks lower-capacity cores as E-cores.
	hyb := new_sysfs_fixture_dir('hybrid')
	defer {
		os.rmdir_all(hyb) or {}
	}
	write_fixture_cpu(hyb, 0, 0, 0, '0-1', '1')
	write_sysfs_file(os.join_path(hyb, 'cpu0', 'cpu_capacity'), '1024\n')
	write_fixture_cpu(hyb, 1, 0, 1, '0-1', '1')
	write_sysfs_file(os.join_path(hyb, 'cpu1', 'cpu_capacity'), '512\n')
	hyb_cores := parse_cpu_topology_from_dir(hyb)
	assert hyb_cores.len == 2
	assert hyb_cores[0].is_p_core
	assert !hyb_cores[1].is_p_core
	hyb_plan := plan_cpu_affinity(hyb_cores, 0, 1, 0, 1)
	assert hyb_plan.owner_cpus == [0]
	assert hyb_plan.background_cpus == [1]
	assert hyb_plan.disjoint

	// 3-tier capacity keeps middle tier as P-core; favored-core turbo keeps all as P-core.
	tier3 := new_sysfs_fixture_dir('tier3')
	defer {
		os.rmdir_all(tier3) or {}
	}
	write_fixture_cpu(tier3, 0, 0, 0, '0-2', '1')
	write_sysfs_file(os.join_path(tier3, 'cpu0', 'cpu_capacity'), '1024\n')
	write_fixture_cpu(tier3, 1, 0, 1, '0-2', '1')
	write_sysfs_file(os.join_path(tier3, 'cpu1', 'cpu_capacity'), '768\n')
	write_fixture_cpu(tier3, 2, 0, 2, '0-2', '1')
	write_sysfs_file(os.join_path(tier3, 'cpu2', 'cpu_capacity'), '384\n')
	t3_cores := parse_cpu_topology_from_dir(tier3)
	assert t3_cores.len == 3
	assert t3_cores[0].is_p_core && t3_cores[1].is_p_core && !t3_cores[2].is_p_core

	turbo := new_sysfs_fixture_dir('turbo')
	defer {
		os.rmdir_all(turbo) or {}
	}
	write_fixture_cpu(turbo, 0, 0, 0, '0-1', '1')
	write_sysfs_file(os.join_path(turbo, 'cpu0', 'cpu_capacity'), '1024\n')
	write_fixture_cpu(turbo, 1, 0, 1, '0-1', '1')
	write_sysfs_file(os.join_path(turbo, 'cpu1', 'cpu_capacity'), '960\n')
	tb_cores := parse_cpu_topology_from_dir(turbo)
	assert tb_cores.len == 2 && tb_cores[0].is_p_core && tb_cores[1].is_p_core
}

fn test_parse_cpulist_and_live_host_discovery() {
	assert parse_cpulist('0-3,8,2-4') or { []int{} } == [0, 1, 2, 3, 4, 8]
	max_ids := parse_cpulist('2147483640-2147483647') or { panic('max_int range must succeed') }
	assert max_ids == [2147483640, 2147483641, 2147483642, 2147483643, 2147483644, 2147483645,
		2147483646, 2147483647]
	assert parse_cpulist('') == none
	assert parse_cpulist('9-3') == none
	assert parse_cpulist('0-50000') == none
	assert parse_cpulist('0-a') == none
	assert parse_cpulist('0--1') == none
	assert parse_cpulist('-5') == none
	assert parse_cpulist('5-') == none
	// Exact total-ID cap (16384) succeeds; +1 more ID via zero-span range fails closed (kills +1 -> -1).
	exact_cap := parse_cpulist('0-4095,4096-8191,8192-12287,12288-16383') or {
		panic('exact max_cpulist_total_ids must succeed')
	}
	assert exact_cap.len == max_cpulist_total_ids
	assert parse_cpulist('0-4095,4096-8191,8192-12287,12288-16383,16384-16384') == none

	host_cores := discover_cpu_topology()
	plan := plan_cpu_affinity(host_cores, 0, 1, 2, 1)
	assert plan.disjoint
	if os.is_file('/sys/devices/system/cpu/cpu0/topology/core_id') {
		assert host_cores.len > 0
		assert plan.owner_cpus.len > 0
	}
}
