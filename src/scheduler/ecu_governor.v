module scheduler

import cuda
import os
import strconv

// ---------------------------------------------------------------------------
// D8-06: Active NVML SM clock governor (PowerClockGovernor), Linux PSI /
// cgroup v2 memory-pressure supervisor (EcuSupervisor), systemd-oomd load
// pacer (OomdPacer), Windows commit-limit guard (CommitLimitGuard), and
// P-core / L3 CPU thread affinity planner (CpuAffinityPlanner).
// ---------------------------------------------------------------------------

pub enum ClockGovernorState {
	nominal
	idle_boost_save
	power_capped
	thermal_back_off
	emergency_clamp
}

pub struct PowerClockTelemetry {
pub:
	temp_c          f32
	power_w         f32
	tdp_w           f32 = 450.0
	sm_util_pct     f32
	active_decodes  int
	active_prefills int
	thermal_hw_slow bool
}

pub struct ClockGovernorDecision {
pub:
	state           ClockGovernorState
	target_sm_mhz   int
	power_cap_scale f32
	chunk_scale     f32
}

pub struct PowerClockGovernor {
pub mut:
	enabled        bool = true
	min_sm_mhz     int  = 900
	base_sm_mhz    int  = 2100
	max_sm_mhz     int  = 2850
	idle_sm_mhz    int  = 1200
	temp_warn_c    f32  = 78.0
	temp_crit_c    f32  = 86.0
	temp_emerg_c   f32  = 92.0
	last_sm_mhz    int  = 2100
	last_state     ClockGovernorState = .nominal
	cool_streak    int
}

pub fn new_power_clock_governor() PowerClockGovernor {
	return PowerClockGovernor{}
}

pub fn (mut g PowerClockGovernor) evaluate(t PowerClockTelemetry) ClockGovernorDecision {
	min_mhz := if g.min_sm_mhz > 0 { g.min_sm_mhz } else { 900 }
	max_mhz := if g.max_sm_mhz >= min_mhz { g.max_sm_mhz } else { min_mhz }
	base_mhz := clamp_int(g.base_sm_mhz, min_mhz, max_mhz)
	idle_mhz := clamp_int(g.idle_sm_mhz, min_mhz, base_mhz)

	if !g.enabled {
		g.last_sm_mhz = base_mhz
		g.last_state = .nominal
		return ClockGovernorDecision{
			state:           .nominal
			target_sm_mhz:   base_mhz
			power_cap_scale: 1.0
			chunk_scale:     1.0
		}
	}

	// Emergency thermal or hardware thermal-slowdown trip: immediate hard clamp.
	if t.thermal_hw_slow || t.temp_c >= g.temp_emerg_c {
		g.cool_streak = 0
		g.last_sm_mhz = min_mhz
		g.last_state = .emergency_clamp
		return ClockGovernorDecision{
			state:           .emergency_clamp
			target_sm_mhz:   min_mhz
			power_cap_scale: 0.65
			chunk_scale:     0.25
		}
	}

	// Critical thermal band: linear back-off between base and min.
	if t.temp_c >= g.temp_crit_c {
		g.cool_streak = 0
		span := if g.temp_emerg_c > g.temp_crit_c { g.temp_emerg_c - g.temp_crit_c } else { f32(6.0) }
		frac := clamp_f32((t.temp_c - g.temp_crit_c) / span, 0.0, 1.0)
		target := clamp_int(base_mhz - int(f32(base_mhz - min_mhz) * (f32(0.4) + f32(0.6) * frac)),
			min_mhz, max_mhz)
		g.last_sm_mhz = target
		g.last_state = .thermal_back_off
		return ClockGovernorDecision{
			state:           .thermal_back_off
			target_sm_mhz:   target
			power_cap_scale: f32(0.85) - f32(0.15) * frac
			chunk_scale:     f32(0.65) - f32(0.25) * frac
		}
	}

	// Power-capped regime: power draw >= 95% of TDP.
	tdp := if t.tdp_w > 0.0 { t.tdp_w } else { f32(450.0) }
	if t.power_w >= tdp * f32(0.95) || t.temp_c >= g.temp_warn_c {
		g.cool_streak = 0
		ratio := clamp_f32(tdp / if t.power_w > 1.0 { t.power_w } else { tdp }, 0.75, 1.0)
		target := clamp_int(int(f32(base_mhz) * ratio), min_mhz, base_mhz)
		g.last_sm_mhz = target
		g.last_state = .power_capped
		return ClockGovernorDecision{
			state:           .power_capped
			target_sm_mhz:   target
			power_cap_scale: ratio
			chunk_scale:     0.80
		}
	}

	// Idle power-saving mode: no active jobs and low SM utilization.
	if t.active_decodes <= 0 && t.active_prefills <= 0 && t.sm_util_pct < 10.0 {
		g.cool_streak++
		g.last_sm_mhz = idle_mhz
		g.last_state = .idle_boost_save
		return ClockGovernorDecision{
			state:           .idle_boost_save
			target_sm_mhz:   idle_mhz
			power_cap_scale: 0.80
			chunk_scale:     1.0
		}
	}

	// Nominal active load: gradual recovery with hysteresis after thermal back-off.
	g.cool_streak++
	desired := if t.active_decodes > 0 && t.temp_c < g.temp_warn_c - 6.0 {
		max_mhz
	} else {
		base_mhz
	}
	mut target := desired
	if g.last_state == .emergency_clamp || g.last_state == .thermal_back_off {
		// Step up by at most 150 MHz per nominal sample to avoid thermal oscillation.
		step_cap := g.last_sm_mhz + 150
		if target > step_cap {
			target = step_cap
		}
	}
	target = clamp_int(target, min_mhz, max_mhz)
	g.last_sm_mhz = target
	g.last_state = .nominal
	return ClockGovernorDecision{
		state:           .nominal
		target_sm_mhz:   target
		power_cap_scale: 1.0
		chunk_scale:     1.0
	}
}

pub struct PsiMemoryStats {
pub:
	some_avg10  f32
	some_avg60  f32
	some_avg300 f32
	some_total  u64
	full_avg10  f32
	full_avg60  f32
	full_avg300 f32
	full_total  u64
	valid       bool
}

// parse_psi_memory parses Linux /proc/pressure/memory text into PsiMemoryStats.
pub fn parse_psi_memory(raw string) PsiMemoryStats {
	mut out := PsiMemoryStats{}
	mut saw_any := false
	for line_raw in raw.split_into_lines() {
		line := line_raw.trim_space()
		if line.len == 0 {
			continue
		}
		is_some := line.starts_with('some ')
		is_full := line.starts_with('full ')
		if !is_some && !is_full {
			continue
		}
		saw_any = true
		for tok in line.split(' ') {
			if tok.starts_with('avg10=') {
				v := f32(strconv.atof64(tok.all_after('avg10=')) or { 0.0 })
				if is_some {
					out = PsiMemoryStats{ ...out, some_avg10: v }
				} else {
					out = PsiMemoryStats{ ...out, full_avg10: v }
				}
			} else if tok.starts_with('avg60=') {
				v := f32(strconv.atof64(tok.all_after('avg60=')) or { 0.0 })
				if is_some {
					out = PsiMemoryStats{ ...out, some_avg60: v }
				} else {
					out = PsiMemoryStats{ ...out, full_avg60: v }
				}
			} else if tok.starts_with('avg300=') {
				v := f32(strconv.atof64(tok.all_after('avg300=')) or { 0.0 })
				if is_some {
					out = PsiMemoryStats{ ...out, some_avg300: v }
				} else {
					out = PsiMemoryStats{ ...out, full_avg300: v }
				}
			} else if tok.starts_with('total=') {
				v := strconv.parse_uint(tok.all_after('total='), 10, 64) or { u64(0) }
				if is_some {
					out = PsiMemoryStats{ ...out, some_total: v }
				} else {
					out = PsiMemoryStats{ ...out, full_total: v }
				}
			}
		}
	}
	return PsiMemoryStats{ ...out, valid: saw_any }
}

pub struct CgroupMemStats {
pub:
	current_bytes u64
	high_bytes    u64
	max_bytes     u64
	valid         bool
}

fn parse_cgroup_mem_value(raw string) u64 {
	s := raw.trim_space()
	if s.len == 0 || s == 'max' {
		return 0
	}
	return strconv.parse_uint(s, 10, 64) or { u64(0) }
}

fn read_cgroup_mem_stats() CgroupMemStats {
	hw := cuda.probe_hardware_resources('/')
	if hw.cgroup_active {
		return CgroupMemStats{
			current_bytes: hw.cgroup_current_bytes
			high_bytes:    0
			max_bytes:     hw.cgroup_limit_bytes
			valid:         true
		}
	}
	cur_raw := os.read_file('/sys/fs/cgroup/memory.current') or { return CgroupMemStats{} }
	high_raw := os.read_file('/sys/fs/cgroup/memory.high') or {
		eprintln('[ecu_governor] WARN: failed to read /sys/fs/cgroup/memory.high: ${err}')
		''
	}
	max_raw := os.read_file('/sys/fs/cgroup/memory.max') or {
		eprintln('[ecu_governor] WARN: failed to read /sys/fs/cgroup/memory.max: ${err}')
		''
	}
	return CgroupMemStats{
		current_bytes: parse_cgroup_mem_value(cur_raw)
		high_bytes:    parse_cgroup_mem_value(high_raw)
		max_bytes:     parse_cgroup_mem_value(max_raw)
		valid:         true
	}
}

pub fn (c CgroupMemStats) utilization_ratio() f32 {
	if !c.valid {
		return 0.0
	}
	limit := if c.max_bytes > 0 {
		c.max_bytes
	} else if c.high_bytes > 0 {
		c.high_bytes
	} else {
		u64(0)
	}
	if limit == 0 {
		return 0.0
	}
	return clamp_f32(f32(f64(c.current_bytes) / f64(limit)), 0.0, 2.0)
}

pub struct OomdPacer {
pub mut:
	psi_full_pause_pct  f32 = 20.0
	psi_some_warn_pct   f32 = 35.0
	swap_used_pause_pct f32 = 85.0
	cgroup_pause_ratio  f32 = 0.92
	pause_admissions    bool
	pacing_factor       f32 = 1.0
}

pub struct OomdPacerVerdict {
pub:
	pause_admissions bool
	pacing_factor    f32
	reason           string
}

pub fn (mut p OomdPacer) evaluate(psi &PsiMemoryStats, cg CgroupMemStats, swap_used_pct f32) OomdPacerVerdict {
	cg_ratio := cg.utilization_ratio()
	if (psi.valid && psi.full_avg10 >= p.psi_full_pause_pct)
		|| swap_used_pct >= p.swap_used_pause_pct
		|| cg_ratio >= p.cgroup_pause_ratio {
		p.pause_admissions = true
		p.pacing_factor = 0.25
		reason := if psi.valid && psi.full_avg10 >= p.psi_full_pause_pct {
			'psi_full_avg10'
		} else if swap_used_pct >= p.swap_used_pause_pct {
			'swap_exhaustion'
		} else {
			'cgroup_memory_max'
		}
		return OomdPacerVerdict{
			pause_admissions: true
			pacing_factor:    0.25
			reason:           reason
		}
	}
	if (psi.valid && psi.some_avg10 >= p.psi_some_warn_pct) || cg_ratio >= 0.80 || swap_used_pct >= 65.0 {
		p.pause_admissions = false
		p.pacing_factor = 0.50
		return OomdPacerVerdict{
			pause_admissions: false
			pacing_factor:    0.50
			reason:           'memory_pressure_throttle'
		}
	}
	p.pause_admissions = false
	p.pacing_factor = 1.0
	return OomdPacerVerdict{
		pause_admissions: false
		pacing_factor:    1.0
		reason:           'ok'
	}
}

pub struct CommitLimitGuard {
pub mut:
	min_headroom_bytes u64 = u64(2) * 1024 * 1024 * 1024 // 2 GiB
	max_commit_ratio   f32 = 0.90
}

pub struct CommitLimitVerdict {
pub:
	allow_alloc   bool
	chunk_scale   f32
	headroom_byte u64
	reason        string
}

pub fn (g &CommitLimitGuard) check(commit_charge_bytes u64, commit_limit_bytes u64, requested_bytes u64) CommitLimitVerdict {
	if commit_limit_bytes == 0 {
		return CommitLimitVerdict{
			allow_alloc:   true
			chunk_scale:   1.0
			headroom_byte: 0
			reason:        'unlimited'
		}
	}
	if requested_bytes >= commit_limit_bytes
		|| commit_charge_bytes >= commit_limit_bytes - requested_bytes {
		return CommitLimitVerdict{
			allow_alloc:   false
			chunk_scale:   0.25
			headroom_byte: 0
			reason:        'commit_limit_exceeded'
		}
	}
	projected := commit_charge_bytes + requested_bytes
	rem := commit_limit_bytes - projected
	ratio := f32(f64(projected) / f64(commit_limit_bytes))
	if rem < g.min_headroom_bytes || ratio > g.max_commit_ratio {
		return CommitLimitVerdict{
			allow_alloc:   false
			chunk_scale:   0.35
			headroom_byte: rem
			reason:        'commit_headroom_low'
		}
	}
	scale := if ratio > 0.80 { f32(0.70) } else { f32(1.0) }
	return CommitLimitVerdict{
		allow_alloc:   true
		chunk_scale:   scale
		headroom_byte: rem
		reason:        'ok'
	}
}

pub enum EcuPressureLevel {
	green
	yellow
	orange
	red
}

pub struct EcuInputSnapshot {
pub:
	gpu                 PowerClockTelemetry
	psi                 PsiMemoryStats
	cgroup              CgroupMemStats
	swap_used_pct       f32
	commit_charge_bytes u64
	commit_limit_bytes  u64
	requested_bytes     u64
	base_max_batch      int = 8
}

pub struct EcuSupervisionVerdict {
pub:
	pressure         EcuPressureLevel
	clock            ClockGovernorDecision
	oomd             OomdPacerVerdict
	commit           CommitLimitVerdict
	chunk_scale      f32
	max_batch_cap    int
	pause_admissions bool
}

pub struct EcuSupervisor {
pub mut:
	enabled          bool
	clock_gov        PowerClockGovernor
	oomd_pacer       OomdPacer
	commit_guard     CommitLimitGuard
	last_verdict     EcuSupervisionVerdict
	evaluations      u64
}

pub fn new_ecu_supervisor(enabled bool) EcuSupervisor {
	return EcuSupervisor{
		enabled:      enabled
		clock_gov:    new_power_clock_governor()
		oomd_pacer:   OomdPacer{}
		commit_guard: CommitLimitGuard{}
	}
}

pub fn read_host_psi_memory() PsiMemoryStats {
	raw := os.read_file('/proc/pressure/memory') or { return PsiMemoryStats{} }
	return parse_psi_memory(raw)
}

pub fn (mut sup EcuSupervisor) evaluate(inp &EcuInputSnapshot) EcuSupervisionVerdict {
	sup.evaluations++
	base_mb := if inp.base_max_batch > 0 { inp.base_max_batch } else { 1 }
	clk := sup.clock_gov.evaluate(inp.gpu)
	oomd := sup.oomd_pacer.evaluate(&inp.psi, inp.cgroup, inp.swap_used_pct)
	com := sup.commit_guard.check(inp.commit_charge_bytes, inp.commit_limit_bytes, inp.requested_bytes)

	mut scale := clk.chunk_scale
	if oomd.pacing_factor < scale {
		scale = oomd.pacing_factor
	}
	if com.chunk_scale < scale {
		scale = com.chunk_scale
	}
	scale = clamp_f32(scale, 0.25, 1.0)

	pause := oomd.pause_admissions || !com.allow_alloc || clk.state == .emergency_clamp
	mut mb_cap := base_mb
	mut level := EcuPressureLevel.green
	if pause {
		level = .red
		mb_cap = 1
	} else if scale <= 0.50 || clk.state == .thermal_back_off {
		level = .orange
		mb_cap = if base_mb > 2 { base_mb / 2 } else { 1 }
	} else if scale < 0.90 || clk.state == .power_capped {
		level = .yellow
		mb_cap = if base_mb > 1 { (base_mb * 3 + 3) / 4 } else { 1 }
	}
	v := EcuSupervisionVerdict{
		pressure:         level
		clock:            clk
		oomd:             oomd
		commit:           com
		chunk_scale:      scale
		max_batch_cap:    mb_cap
		pause_admissions: pause
	}
	sup.last_verdict = v
	return v
}

// ---------------------------------------------------------------------------
// P-core / L3 CPU thread affinity pinning planner
// ---------------------------------------------------------------------------

pub struct CpuCoreInfo {
pub:
	cpu_id      int
	physical_id int
	l3_domain   int
	numa_node   int
	is_p_core   bool
	is_smt      bool
}

pub struct AffinityPlan {
pub:
	owner_cpus      []int
	http_cpus       []int
	background_cpus []int
	disjoint        bool
}

// plan_cpu_affinity assigns latency-critical owner threads to non-SMT P-cores
// in preferred_numa/L3, HTTP worker threads to remaining P-cores, and
// background spill/IO threads to E-cores (or secondary L3 domains).
fn plan_cpu_affinity(cores []CpuCoreInfo, preferred_numa int, owner_count int, http_count int, bg_count int) AffinityPlan {
	if cores.len == 0 {
		return AffinityPlan{ disjoint: true }
	}
	mut used := map[int]bool{}
	mut owner := []int{}
	mut http_w := []int{}
	mut bg := []int{}

	// Pass 1: owner threads -> primary (non-SMT) P-cores on preferred NUMA.
	for c in cores {
		if owner.len >= owner_count {
			break
		}
		if c.is_p_core && !c.is_smt && c.numa_node == preferred_numa && !used[c.cpu_id] {
			owner << c.cpu_id
			used[c.cpu_id] = true
		}
	}
	// Fallback for owner: any non-SMT P-core, then any P-core, then any core.
	for c in cores {
		if owner.len >= owner_count {
			break
		}
		if c.is_p_core && !used[c.cpu_id] {
			owner << c.cpu_id
			used[c.cpu_id] = true
		}
	}
	for c in cores {
		if owner.len >= owner_count {
			break
		}
		if !used[c.cpu_id] {
			owner << c.cpu_id
			used[c.cpu_id] = true
		}
	}

	// Pass 2: HTTP workers -> remaining P-cores (prefer non-SMT first).
	for c in cores {
		if http_w.len >= http_count {
			break
		}
		if c.is_p_core && !c.is_smt && !used[c.cpu_id] {
			http_w << c.cpu_id
			used[c.cpu_id] = true
		}
	}
	for c in cores {
		if http_w.len >= http_count {
			break
		}
		if c.is_p_core && !used[c.cpu_id] {
			http_w << c.cpu_id
			used[c.cpu_id] = true
		}
	}
	for c in cores {
		if http_w.len >= http_count {
			break
		}
		if !used[c.cpu_id] {
			http_w << c.cpu_id
			used[c.cpu_id] = true
		}
	}

	// Pass 3: background IO / spill -> E-cores first, then unused cores.
	for c in cores {
		if bg.len >= bg_count {
			break
		}
		if !c.is_p_core && !used[c.cpu_id] {
			bg << c.cpu_id
			used[c.cpu_id] = true
		}
	}
	for c in cores {
		if bg.len >= bg_count {
			break
		}
		if !used[c.cpu_id] {
			bg << c.cpu_id
			used[c.cpu_id] = true
		}
	}

	// Verify strict disjointness across all three sets.
	mut seen := map[int]bool{}
	mut disjoint := true
	for id in owner {
		if seen[id] {
			disjoint = false
		}
		seen[id] = true
	}
	for id in http_w {
		if seen[id] {
			disjoint = false
		}
		seen[id] = true
	}
	for id in bg {
		if seen[id] {
			disjoint = false
		}
		seen[id] = true
	}
	return AffinityPlan{
		owner_cpus:      owner
		http_cpus:       http_w
		background_cpus: bg
		disjoint:        disjoint
	}
}

fn format_cpu_list(cpus []int) string {
	mut parts := []string{cap: cpus.len}
	for c in cpus {
		parts << c.str()
	}
	return parts.join(',')
}

@[inline]
fn clamp_int(v int, lo int, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

@[inline]
fn clamp_f32(v f32, lo f32, hi f32) f32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
