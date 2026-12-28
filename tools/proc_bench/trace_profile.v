// Sweep-line critical-path profiler, metadata-only Chrome trace lane export,
// duplicate-compile recheck waste detector, and Linux /proc process-tree
// sampler (CPU%, aggregate RSS, proc count, swap/pageout deltas, MemGuard).
module main

import os
import strings
import time

struct TraceSpan {
	name       string
	category   string
	worker     string
	start_ms   f64
	end_ms     f64
	is_compile bool
	key        string
}

struct SweepProfileResult {
	total_wall_ms    f64
	busy_wall_ms     f64
	weighted_total_ms f64
	weighted_shares  map[string]f64
	max_concurrency  int
	recheck_count    int
	recheck_waste_ms f64
	duplicate_keys   []string
}

struct SweepEvent {
	ts_ms    f64
	is_start bool
	span_idx int
}

fn json_escape_pb(s string) string {
	mut sb := strings.new_builder(s.len + 8)
	for i := 0; i < s.len; i++ {
		c := s[i]
		match c {
			`"` { sb.write_string('\\"') }
			`\\` { sb.write_string('\\\\') }
			`\n` { sb.write_string('\\n') }
			`\r` { sb.write_string('\\r') }
			`\t` { sb.write_string('\\t') }
			else {
				if c < 0x20 {
					sb.write_string('\\u00${c:02x}')
				} else {
					sb.write_u8(c)
				}
			}
		}
	}
	return sb.str()
}

fn compute_sweep_profile(spans []TraceSpan) !SweepProfileResult {
	mut events := []SweepEvent{cap: spans.len * 2}
	mut min_ts := 0.0
	mut max_ts := 0.0
	mut first := true
	mut seen_compile := map[string]int{}
	mut dup_seen := map[string]bool{}
	mut dup_keys := []string{}
	mut recheck_count := 0
	mut recheck_waste := 0.0

	for i, sp in spans {
		if sp.end_ms < sp.start_ms {
			return error('invalid span `${sp.name}`: end_ms (${sp.end_ms}) < start_ms (${sp.start_ms})')
		}
		if first || sp.start_ms < min_ts {
			min_ts = sp.start_ms
			first = false
		}
		if sp.end_ms > max_ts {
			max_ts = sp.end_ms
		}
		if sp.end_ms > sp.start_ms {
			events << SweepEvent{
				ts_ms:    sp.start_ms
				is_start: true
				span_idx: i
			}
			events << SweepEvent{
				ts_ms:    sp.end_ms
				is_start: false
				span_idx: i
			}
		}
		is_comp := sp.is_compile || sp.category == 'compile'
		if is_comp && sp.key.len > 0 {
			prev := seen_compile[sp.key] or { 0 }
			if prev > 0 {
				recheck_count++
				recheck_waste += sp.end_ms - sp.start_ms
				if !dup_seen[sp.key] {
					dup_seen[sp.key] = true
					dup_keys << sp.key
				}
			}
			seen_compile[sp.key] = prev + 1
		}
	}

	dup_keys.sort()
	events.sort_with_compare(fn (a &SweepEvent, b &SweepEvent) int {
		if a.ts_ms < b.ts_ms {
			return -1
		}
		if a.ts_ms > b.ts_ms {
			return 1
		}
		// Process end events before start events at equal timestamps.
		if !a.is_start && b.is_start {
			return -1
		}
		if a.is_start && !b.is_start {
			return 1
		}
		return 0
	})

	mut active := map[int]bool{}
	mut shares := map[string]f64{}
	mut busy_ms := 0.0
	mut weighted_sum := 0.0
	mut max_conc := 0
	mut prev_ts := min_ts

	for ev in events {
		dt := ev.ts_ms - prev_ts
		if dt > 0.0 && active.len > 0 {
			busy_ms += dt
			share := dt / f64(active.len)
			for idx, _ in active {
				label := spans[idx].name
				shares[label] = (shares[label] or { 0.0 }) + share
				weighted_sum += share
			}
		}
		if ev.is_start {
			active[ev.span_idx] = true
			if active.len > max_conc {
				max_conc = active.len
			}
		} else {
			active.delete(ev.span_idx)
		}
		prev_ts = ev.ts_ms
	}

	return SweepProfileResult{
		total_wall_ms:     if first { 0.0 } else { max_ts - min_ts }
		busy_wall_ms:      busy_ms
		weighted_total_ms: weighted_sum
		weighted_shares:   shares
		max_concurrency:   max_conc
		recheck_count:     recheck_count
		recheck_waste_ms:  recheck_waste
		duplicate_keys:    dup_keys
	}
}

fn export_chrome_trace_json(spans []TraceSpan) string {
	mut worker_ids := map[string]int{}
	mut next_tid := 1
	for sp in spans {
		w := if sp.worker.len > 0 { sp.worker } else { 'worker-0' }
		if w !in worker_ids {
			worker_ids[w] = next_tid
			next_tid++
		}
	}
	mut sb := strings.new_builder(2048)
	sb.write_string('{"traceEvents":[')
	mut emitted := 0
	for w, tid in worker_ids {
		if emitted > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string('{"name":"thread_name","ph":"M","pid":1,"tid":${tid},"args":{"name":"${json_escape_pb(w)}"}}')
		emitted++
	}
	for sp in spans {
		w := if sp.worker.len > 0 { sp.worker } else { 'worker-0' }
		tid := worker_ids[w]
		ts_us := sp.start_ms * 1000.0
		dur_us := (sp.end_ms - sp.start_ms) * 1000.0
		if dur_us < 0.0 {
			continue
		}
		if emitted > 0 {
			sb.write_u8(`,`)
		}
		cat := if sp.category.len > 0 { sp.category } else { 'task' }
		sb.write_string('{"name":"${json_escape_pb(sp.name)}","cat":"${json_escape_pb(cat)}","ph":"X","pid":1,"tid":${tid},"ts":${ts_us:.3f},"dur":${dur_us:.3f},"args":{"is_compile":${sp.is_compile}}}')
		emitted++
	}
	sb.write_string(']}')
	return sb.str()
}

struct ProcTreeSample {
	elapsed_ms    i64
	proc_count    int
	total_rss_kib i64
	cpu_ticks     u64
	cpu_pct       f64
	pswpout_delta u64
	pgpgout_delta u64
	mem_avail_kib i64
	mem_total_kib i64
}

struct ProcTreeProfileReport {
	schema               string = 'esv-proc-tree-profile'
	schema_version       int    = 1
	command              []string
	interval_ms          i64
	elapsed_ms           i64
	exit_code            int
	term_signal          int
	peak_rss_kib         i64
	peak_proc_count      int
	total_pswpout_delta  u64
	total_pgpgout_delta  u64
	mem_guard_triggered  bool
	mem_guard_reason     string
	samples              []ProcTreeSample
}

struct ProcStatMini {
	pid   int
	ppid  int
	ticks u64
	rss   i64
}

fn parse_proc_stat_line(line string) ?ProcStatMini {
	rparen := line.last_index(')') or { return none }
	if rparen + 2 >= line.len {
		return none
	}
	pid := line.all_before(' ').trim_space().int()
	if pid <= 0 {
		return none
	}
	rest := line[rparen + 2..].trim_space().split_any(' \t')
	// After ") ": [0]=state, [1]=ppid, [11]=utime, [12]=stime, [21]=rss
	if rest.len < 22 {
		return none
	}
	ppid := rest[1].int()
	utime := rest[11].u64()
	stime := rest[12].u64()
	rss_pages := rest[21].i64()
	return ProcStatMini{
		pid:   pid
		ppid:  ppid
		ticks: utime + stime
		rss:   rss_pages
	}
}

fn parse_meminfo_kib(raw string) !(i64, i64) {
	mut avail := i64(-1)
	mut total := i64(-1)
	for line in raw.split_into_lines() {
		if line.starts_with('MemAvailable:') {
			toks := line[13..].trim_space().split_any(' \t')
			if toks.len > 0 {
				avail = toks[0].i64()
			}
		} else if line.starts_with('MemTotal:') {
			toks := line[9..].trim_space().split_any(' \t')
			if toks.len > 0 {
				total = toks[0].i64()
			}
		}
	}
	if avail < 0 || total <= 0 {
		return error('failed to parse MemAvailable/MemTotal from /proc/meminfo')
	}
	return avail, total
}

fn read_proc_meminfo() !(i64, i64) {
	raw := os.read_file('/proc/meminfo')!
	return parse_meminfo_kib(raw)
}

fn parse_vmstat_pageouts(raw string) (u64, u64) {
	mut pswp := u64(0)
	mut pgpg := u64(0)
	for line in raw.split_into_lines() {
		if line.starts_with('pswpout ') {
			pswp = line[8..].trim_space().u64()
		} else if line.starts_with('pgpgout ') {
			pgpg = line[8..].trim_space().u64()
		}
	}
	return pswp, pgpg
}

fn read_vmstat_pageouts() (u64, u64) {
	raw := os.read_file('/proc/vmstat') or { return 0, 0 }
	return parse_vmstat_pageouts(raw)
}

fn read_proc_rss_kib(pid int, fallback_pages i64) i64 {
	status := os.read_file('/proc/${pid}/status') or { return fallback_pages * 4 }
	for line in status.split_into_lines() {
		if line.starts_with('VmRSS:') {
			toks := line[6..].trim_space().split_any(' \t')
			if toks.len > 0 {
				return toks[0].i64()
			}
		}
	}
	return fallback_pages * 4
}

fn sample_proc_tree_once(root_pid int, elapsed_ms i64, prev_ticks u64, prev_pswp u64, prev_pgpg u64, interval_ms i64) !ProcTreeSample {
	entries := os.ls('/proc') or { return error('failed to list /proc: ${err}') }
	mut by_pid := map[int]ProcStatMini{}
	mut children := map[int][]int{}
	for ent in entries {
		if ent.len == 0 || !ent[0].is_digit() {
			continue
		}
		pid := ent.int()
		if pid <= 0 {
			continue
		}
		raw_stat := os.read_file('/proc/${pid}/stat') or { continue }
		st := parse_proc_stat_line(raw_stat) or { continue }
		by_pid[st.pid] = st
		children[st.ppid] << st.pid
	}
	mut queue := [root_pid]
	mut visited := map[int]bool{}
	mut proc_count := 0
	mut total_rss := i64(0)
	mut total_ticks := u64(0)
	for queue.len > 0 {
		cur := queue.pop()
		if visited[cur] {
			continue
		}
		visited[cur] = true
		if st := by_pid[cur] {
			proc_count++
			total_rss += read_proc_rss_kib(cur, st.rss)
			total_ticks += st.ticks
		}
		for ch in children[cur] {
			if !visited[ch] {
				queue << ch
			}
		}
	}
	pswp, pgpg := read_vmstat_pageouts()
	avail, total := read_proc_meminfo()!
	dt_ticks := if total_ticks >= prev_ticks && prev_ticks > 0 { total_ticks - prev_ticks } else { u64(0) }
	// Standard Linux USER_HZ = 100 ticks/sec.
	cpu_pct := if interval_ms > 0 {
		(f64(dt_ticks) * 1000.0 * 100.0) / (100.0 * f64(interval_ms))
	} else {
		0.0
	}
	return ProcTreeSample{
		elapsed_ms:    elapsed_ms
		proc_count:    proc_count
		total_rss_kib: total_rss
		cpu_ticks:     total_ticks
		cpu_pct:       cpu_pct
		pswpout_delta: if pswp >= prev_pswp { pswp - prev_pswp } else { 0 }
		pgpgout_delta: if pgpg >= prev_pgpg { pgpg - prev_pgpg } else { 0 }
		mem_avail_kib: avail
		mem_total_kib: total
	}
}

fn run_proc_tree_profile(cmd []string, interval_ms i64, max_duration_ms i64, guard MemGuardConfig) !ProcTreeProfileReport {
	if cmd.len == 0 {
		return error('empty command for --tree-profile')
	}
	iv := if interval_ms >= 20 { interval_ms } else { 200 }
	deadline_ms := if max_duration_ms > 0 && max_duration_ms <= 30000 { max_duration_ms } else { 30000 }
	mut c_argv := []&char{cap: cmd.len + 1}
	for arg in cmd {
		c_argv << &char(arg.str)
	}
	c_argv << &char(unsafe { nil })
	mut pid := 0
	spawn_rc := C.es_perf_probe_spawn_pgroup(c_argv.data, &pid)
	if spawn_rc != 0 || pid <= 0 {
		return error('failed to spawn process group for `${cmd[0]}` (errno=${spawn_rc})')
	}
	mut samples := []ProcTreeSample{}
	mut peak_rss := i64(0)
	mut peak_procs := 0
	base_pswp, base_pgpg := read_vmstat_pageouts()
	mut prev_pswp := base_pswp
	mut prev_pgpg := base_pgpg
	mut prev_ticks := u64(0)
	mut guard_hit := false
	mut guard_reason := ''
	mut exit_code := 0
	mut term_sig := 0
	sw := time.new_stopwatch()

	for {
		elapsed := sw.elapsed().milliseconds()
		if s := sample_proc_tree_once(pid, elapsed, prev_ticks, prev_pswp, prev_pgpg, iv) {
			samples << s
			prev_ticks = s.cpu_ticks
			prev_pswp += s.pswpout_delta
			prev_pgpg += s.pgpgout_delta
			if s.total_rss_kib > peak_rss {
				peak_rss = s.total_rss_kib
			}
			if s.proc_count > peak_procs {
				peak_procs = s.proc_count
			}
			ok, reason := check_mem_guard(s.mem_avail_kib, s.mem_total_kib, guard)
			if !ok {
				guard_hit = true
				guard_reason = reason
				C.es_perf_probe_kill_pgroup(pid, 200)
				term_sig = 9
				exit_code = -1
				break
			}
		}
		mut done := 0
		mut ec := 0
		mut ts := 0
		mut mrss := i64(0)
		poll_rc := C.es_perf_probe_poll_child(pid, &done, &ec, &ts, &mrss)
		if poll_rc != 0 {
			return error('wait4 failed on pid ${pid} (errno=${poll_rc})')
		}
		if mrss > peak_rss {
			peak_rss = mrss
		}
		if done != 0 {
			exit_code = ec
			term_sig = ts
			break
		}
		if elapsed >= deadline_ms {
			C.es_perf_probe_kill_pgroup(pid, 200)
			guard_hit = true
			guard_reason = 'exceeded max duration ${deadline_ms}ms'
			term_sig = 9
			exit_code = -1
			break
		}
		time.sleep(iv * time.millisecond)
	}

	end_pswp, end_pgpg := read_vmstat_pageouts()
	return ProcTreeProfileReport{
		command:             cmd
		interval_ms:         iv
		elapsed_ms:          sw.elapsed().milliseconds()
		exit_code:           exit_code
		term_signal:         term_sig
		peak_rss_kib:        peak_rss
		peak_proc_count:     peak_procs
		total_pswpout_delta: if end_pswp >= base_pswp { end_pswp - base_pswp } else { 0 }
		total_pgpgout_delta: if end_pgpg >= base_pgpg { end_pgpg - base_pgpg } else { 0 }
		mem_guard_triggered: guard_hit
		mem_guard_reason:    guard_reason
		samples:             samples
	}
}
