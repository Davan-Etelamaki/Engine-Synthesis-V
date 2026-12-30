module main

// Fair-share dynamic worker-slot coordination shared with test_runner and
// cpu_budget.sh via ${ESV_FV_WORK_TMP}/lane_slots{,.lock}.

import os

#include <stdio.h>

fn C.rename(oldpath &char, newpath &char) int

struct PccSlotBox {
mut:
	val int
}

fn pcc_pid_alive(lp int) bool {
	if lp <= 0 {
		return false
	}
	stat := os.read_file('/proc/${lp}/stat') or { return false }
	ridx := stat.last_index(') ') or { return false }
	if ridx + 2 >= stat.len {
		return false
	}
	return stat[ridx + 2] !in [u8(`Z`), u8(`X`), u8(`x`)]
}

fn dynamic_pool_jobs(base_jobs int, max_jobs int, work_tmp string, lane_pid int) int {
	if lane_pid <= 0 || work_tmp == '' || max_jobs <= base_jobs
		|| !os.is_file(os.join_path(work_tmp, 'lanes_recorded')) {
		return base_jobs
	}
	slots_path := os.join_path(work_tmp, 'lane_slots')
	lock_path := os.join_path(work_tmp, 'lane_slots.lock')
	mut box := &PccSlotBox{
		val: base_jobs
	}
	with_pcc_lock(lock_path, fn [slots_path, base_jobs, max_jobs, lane_pid, mut box] () ! {
		raw := os.read_file(slots_path) or { return }
		mut active_other := 0
		mut alive_other_lanes := 0
		mut seen := map[int]bool{}
		mut kept := []string{}
		for line in raw.split_into_lines() {
			trimmed := line.trim_space()
			if trimmed == '' {
				continue
			}
			parts := trimmed.fields()
			if parts.len < 2 {
				continue
			}
			lp := parts[0].int()
			ls := parts[1].int()
			if lp <= 0 || ls <= 0 || lp == lane_pid || seen[lp] {
				continue
			}
			seen[lp] = true
			if pcc_pid_alive(lp) {
				active_other += ls
				alive_other_lanes++
				kept << '${lp} ${ls}'
			}
		}
		total_lanes := alive_other_lanes + 1
		mut fair_cap := (max_jobs + total_lanes - 1) / total_lanes
		if fair_cap < base_jobs {
			fair_cap = base_jobs
		}
		mut avail := max_jobs - active_other
		if avail > fair_cap {
			avail = fair_cap
		}
		if avail < base_jobs {
			avail = base_jobs
		}
		if avail > max_jobs {
			avail = max_jobs
		}
		if avail < 1 {
			avail = 1
		}
		box.val = avail
		kept << '${lane_pid} ${avail}'
		new_content := kept.join('\n') + '\n'
		if new_content == raw {
			return
		}
		tmp := '${slots_path}.tmp.${os.getpid()}'
		os.write_file(tmp, new_content) or {
			os.rm(tmp) or {}
			return
		}
		if C.rename(&char(tmp.str), &char(slots_path.str)) != 0 {
			os.rm(tmp) or {}
		}
	}) or { return base_jobs }
	return box.val
}

fn release_pool_slots(base_jobs int, work_tmp string, lane_pid int) {
	if work_tmp == '' || lane_pid <= 0 || !os.is_file(os.join_path(work_tmp, 'lanes_recorded')) {
		return
	}
	slots_path := os.join_path(work_tmp, 'lane_slots')
	lock_path := os.join_path(work_tmp, 'lane_slots.lock')
	with_pcc_lock(lock_path, fn [slots_path, base_jobs, lane_pid] () ! {
		raw := os.read_file(slots_path) or { return }
		mut seen := map[int]bool{}
		mut kept := []string{}
		for line in raw.split_into_lines() {
			trimmed := line.trim_space()
			if trimmed == '' {
				continue
			}
			parts := trimmed.fields()
			if parts.len < 2 {
				continue
			}
			lp := parts[0].int()
			ls := parts[1].int()
			if lp <= 0 || ls <= 0 || lp == lane_pid || seen[lp] {
				continue
			}
			seen[lp] = true
			if pcc_pid_alive(lp) {
				kept << '${lp} ${ls}'
			}
		}
		kept << '${lane_pid} ${if base_jobs > 0 { base_jobs } else { 1 }}'
		new_content := kept.join('\n') + '\n'
		if new_content == raw {
			return
		}
		tmp := '${slots_path}.tmp.${os.getpid()}'
		os.write_file(tmp, new_content) or {
			os.rm(tmp) or {}
			return
		}
		if C.rename(&char(tmp.str), &char(slots_path.str)) != 0 {
			os.rm(tmp) or {}
		}
	}) or {}
}
