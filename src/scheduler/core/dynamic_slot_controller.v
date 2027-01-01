// Bidirectional on-the-fly dynamic slot capacity controller.
// Scales active slot capacity to the exact concurrency need (zero extra warm slots
// unless explicitly configured), bounded by live free VRAM, KV page headroom, and
// a lightweight host-RAM OOM scale-up guard. Host RAM pressure never shrinks GPU slots.
module core

import cuda
import kv.gdn
import sys.telemetry
import time

pub struct DynamicSlotConfig {
pub mut:
	enabled               bool
	min_slots             int = 1
	warm_baseline_slots   int
	idle_cooldown_steps   u64 = 256
	idle_reclaim_grace_ms i64 = 2000
	vram_reserve_bytes    u64 = u64(2) * 1024 * 1024 * 1024
	ram_reserve_bytes     u64 = u64(256) * 1024 * 1024 // scale-up OOM guard only (never shrinks GPU slots)
	bytes_per_slot_vram   u64 = u64(192) * 1024 * 1024
	bytes_per_slot_ram    u64 = u64(1) * 1024 * 1024
	pressure_high_water   f64
}

pub enum DynamicSlotAction {
	hold
	scale_up
	scale_down_idle
	scale_down_pressure
}

pub struct DynamicSlotSnapshot {
pub:
	active_jobs      int
	waiting_jobs     int
	reserved_slots   int
	free_vram_bytes  u64
	total_vram_bytes u64
	free_ram_bytes   u64
	total_ram_bytes  u64
	free_kv_pages    int
	pages_per_slot   int
}

pub struct DynamicSlotDecision {
pub:
	action        DynamicSlotAction
	prev_capacity int
	new_capacity  int
	reason        string
}

const dynamic_slot_fail_cooldown_base = u64(64)
const dynamic_slot_fail_cooldown_max = u64(512)
const dynamic_slot_max_u64 = u64(0xffff_ffff_ffff_ffff)

pub struct DynamicSlotController {
pub mut:
	cfg                         DynamicSlotConfig
	active_slot_capacity        int
	idle_steps                  u64
	idle_since_ns               i64
	scale_up_events             u64
	scale_down_events           u64
	eval_steps                  u64
	healthy_steps               u64
	grow_consecutive_failures   u64
	grow_cooldown_steps         u64
	last_grow_fail_step         u64
	shrink_consecutive_failures u64
	shrink_cooldown_steps       u64
	last_shrink_fail_step       u64
	rollback_events             u64
}

fn dynamic_slot_backoff_steps(consecutive_failures u64) u64 {
	if consecutive_failures == 0 {
		return u64(0)
	}
	mut steps := dynamic_slot_fail_cooldown_base
	mut n := consecutive_failures - 1
	for n > 0 && steps < dynamic_slot_fail_cooldown_max {
		steps *= 2
		n--
	}
	return if steps > dynamic_slot_fail_cooldown_max {
		dynamic_slot_fail_cooldown_max
	} else {
		steps
	}
}

fn (c &DynamicSlotController) in_direction_cooldown(is_shrink bool) bool {
	cd := if is_shrink { c.shrink_cooldown_steps } else { c.grow_cooldown_steps }
	if cd == 0 {
		return false
	}
	last := if is_shrink { c.last_shrink_fail_step } else { c.last_grow_fail_step }
	// Unsigned wrapping subtraction handles eval_steps wraparound cleanly.
	elapsed := c.eval_steps - last
	return elapsed < cd
}

fn (mut c DynamicSlotController) record_resize_failure(is_shrink bool) {
	if is_shrink {
		if c.shrink_consecutive_failures < dynamic_slot_max_u64 {
			c.shrink_consecutive_failures++
		}
		c.shrink_cooldown_steps = dynamic_slot_backoff_steps(c.shrink_consecutive_failures)
		c.last_shrink_fail_step = c.eval_steps
	} else {
		if c.grow_consecutive_failures < dynamic_slot_max_u64 {
			c.grow_consecutive_failures++
		}
		c.grow_cooldown_steps = dynamic_slot_backoff_steps(c.grow_consecutive_failures)
		c.last_grow_fail_step = c.eval_steps
	}
	c.idle_steps = 0
	c.healthy_steps = 0
}

fn (mut c DynamicSlotController) reset_failure_backoff(is_shrink bool) {
	if is_shrink {
		c.shrink_consecutive_failures = 0
		c.shrink_cooldown_steps = 0
		c.last_shrink_fail_step = 0
	} else {
		c.grow_consecutive_failures = 0
		c.grow_cooldown_steps = 0
		c.last_grow_fail_step = 0
	}
}

fn (mut c DynamicSlotController) note_healthy_step() {
	if c.grow_consecutive_failures == 0 && c.shrink_consecutive_failures == 0 {
		c.healthy_steps = 0
		return
	}
	c.healthy_steps++
	if c.healthy_steps >= dynamic_slot_fail_cooldown_max {
		c.reset_failure_backoff(false)
		c.reset_failure_backoff(true)
		c.healthy_steps = 0
	}
}

pub type SlotResizeFn = fn (target_slots int) !int

pub type SlotReleaseFn = fn (slot_id int)

pub type AuxSlotResizeFn = fn (target_slots int) !int

fn new_dynamic_slot_controller(initial_slots int, cfg DynamicSlotConfig) DynamicSlotController {
	min_s := if cfg.min_slots > 0 { cfg.min_slots } else { 1 }
	init_s := if initial_slots >= min_s { initial_slots } else { min_s }
	warm_s := if cfg.warm_baseline_slots > 0 {
		if cfg.warm_baseline_slots >= min_s { cfg.warm_baseline_slots } else { min_s }
	} else {
		0
	}
	mut eff_cfg := cfg
	eff_cfg.min_slots = min_s
	eff_cfg.warm_baseline_slots = warm_s
	return DynamicSlotController{
		cfg:                  eff_cfg
		active_slot_capacity: init_s
	}
}

// Crossing below 1 GiB host RAM switches pool monitoring from cgroup to host so the
// 256 MiB ram_reserve_bytes guard halts further scale-up when machine RAM nears exhaustion
// (without shrinking existing GPU slots).
const dynamic_slot_host_ram_emergency_bytes = u64(1) * 1024 * 1024 * 1024

// effective_dynamic_slot_ram returns matching (available_bytes, total_bytes) from the
// active cgroup ceiling unless host-wide RAM drops below both cg_avail and the 1 GiB
// emergency threshold, switching monitoring to host so scale-up halts at ram_reserve_bytes.
fn effective_dynamic_slot_ram(hw cuda.HardwareResourceSnapshot) (u64, u64) {
	cg_lim := if hw.cgroup_limit_bytes > 0 { hw.cgroup_limit_bytes } else { hw.cgroup_high_bytes }
	if hw.cgroup_active && cg_lim > 0 {
		cg_avail := if hw.cgroup_available_bytes > 0 {
			hw.cgroup_available_bytes
		} else if hw.cgroup_current_bytes > 0 && cg_lim > hw.cgroup_current_bytes {
			cg_lim - hw.cgroup_current_bytes
		} else {
			u64(0)
		}
		if hw.meminfo_ok && hw.host_ram_available_bytes < cg_avail
			&& hw.host_ram_available_bytes < dynamic_slot_host_ram_emergency_bytes {
			return hw.host_ram_available_bytes, hw.host_ram_total_bytes
		}
		return cg_avail, cg_lim
	}
	if hw.meminfo_ok {
		return hw.host_ram_available_bytes, hw.host_ram_total_bytes
	}
	return u64(0), u64(0)
}

fn effective_ram_reserve_bytes(total_bytes u64, reserve_bytes u64) u64 {
	return if total_bytes > 0 && reserve_bytes > total_bytes / 4 {
		total_bytes / 4
	} else {
		reserve_bytes
	}
}

fn (s &Scheduler) usable_per_slot_kv_cap() int {
	if s.gdn_mgr.bounded_resident && s.gdn_mgr.resident_cap >= 2
		&& s.on_restore_prefix_pages != none {
		return s.gdn_mgr.resident_cap - 1
	}
	return 0
}

fn memory_under_pressure(free_bytes u64, total_bytes u64, reserve_bytes u64, high_water f64) bool {
	if total_bytes == 0 {
		return false
	}
	if free_bytes < reserve_bytes {
		return true
	}
	if high_water > 0.0 && high_water < 1.0 {
		used_bytes := if total_bytes > free_bytes { total_bytes - free_bytes } else { u64(0) }
		ratio := f64(used_bytes) / f64(total_bytes)
		if ratio >= high_water {
			return true
		}
	}
	return false
}

// evaluate computes the next bidirectional slot capacity transition from live
// concurrency demand and live VRAM / host-RAM / KV-page headroom.
pub fn (mut c DynamicSlotController) evaluate(snap DynamicSlotSnapshot) DynamicSlotDecision {
	prev := if c.active_slot_capacity > 0 { c.active_slot_capacity } else { 1 }
	c.active_slot_capacity = prev
	if !c.cfg.enabled {
		return DynamicSlotDecision{
			action:        .hold
			prev_capacity: prev
			new_capacity:  prev
			reason:        'disabled'
		}
	}
	c.eval_steps++
	min_s := if c.cfg.min_slots > 0 { c.cfg.min_slots } else { 1 }
	active := if snap.active_jobs > 0 { snap.active_jobs } else { 0 }
	waiting := if snap.waiting_jobs > 0 { snap.waiting_jobs } else { 0 }
	if active > 0 || waiting > 0 {
		c.idle_since_ns = 0
	}
	res := if snap.reserved_slots > 0 { snap.reserved_slots } else { 0 }
	demand := active + waiting
	needed_demand := demand + res

	vram_pressure := memory_under_pressure(snap.free_vram_bytes, snap.total_vram_bytes,
		c.cfg.vram_reserve_bytes, c.cfg.pressure_high_water)

	// 1. Physical VRAM pressure releases ONLY unused surplus slots directly to
	//    max(min_slots, active_jobs + reserved_slots) without halving or touching live jobs.
	//    Host RAM pressure never shrinks GPU slots. Grow-failure cooldown never blocks this.
	if vram_pressure {
		c.idle_steps = 0
		live_slots := active + res
		floor_live := if live_slots > min_s { live_slots } else { min_s }
		if prev > floor_live {
			if c.in_direction_cooldown(true) {
				return DynamicSlotDecision{
					action:        .hold
					prev_capacity: prev
					new_capacity:  prev
					reason:        'shrink_failure_cooldown'
				}
			}
			next_cap := floor_live
			c.active_slot_capacity = next_cap
			c.scale_down_events++
			return DynamicSlotDecision{
				action:        .scale_down_pressure
				prev_capacity: prev
				new_capacity:  next_cap
				reason:        'vram_pressure'
			}
		}
		c.note_healthy_step()
		return DynamicSlotDecision{
			action:        .hold
			prev_capacity: prev
			new_capacity:  prev
			reason:        'pressure_at_live_floor'
		}
	}

	// 2. Scale UP on exact demand (no extras): bounded by live free VRAM, KV pages,
	//    and the lightweight extreme host-OOM RAM guard.
	if needed_demand > prev {
		c.idle_steps = 0
		if c.in_direction_cooldown(false) {
			return DynamicSlotDecision{
				action:        .hold
				prev_capacity: prev
				new_capacity:  prev
				reason:        'grow_failure_cooldown'
			}
		}
		mut max_add := needed_demand - prev
		if snap.total_vram_bytes > 0 && c.cfg.bytes_per_slot_vram > 0 {
			avail_vram := if snap.free_vram_bytes > c.cfg.vram_reserve_bytes {
				snap.free_vram_bytes - c.cfg.vram_reserve_bytes
			} else {
				u64(0)
			}
			vram_q := avail_vram / c.cfg.bytes_per_slot_vram
			if vram_q < u64(max_add) {
				max_add = int(vram_q)
			}
		}
		if snap.total_ram_bytes > 0 && c.cfg.bytes_per_slot_ram > 0 {
			eff_ram_reserve := effective_ram_reserve_bytes(snap.total_ram_bytes, c.cfg.ram_reserve_bytes)
			avail_ram := if snap.free_ram_bytes > eff_ram_reserve {
				snap.free_ram_bytes - eff_ram_reserve
			} else {
				u64(0)
			}
			ram_q := avail_ram / c.cfg.bytes_per_slot_ram
			if ram_q < u64(max_add) {
				max_add = int(ram_q)
			}
		}
		if snap.pages_per_slot > 0 && snap.free_kv_pages >= 0 {
			kv_add := snap.free_kv_pages / snap.pages_per_slot
			if kv_add < max_add {
				max_add = kv_add
			}
		}
		if max_add > 0 {
			next_cap := prev + max_add
			c.active_slot_capacity = next_cap
			c.scale_up_events++
			return DynamicSlotDecision{
				action:        .scale_up
				prev_capacity: prev
				new_capacity:  next_cap
				reason:        'concurrency_demand'
			}
		}
		c.note_healthy_step()
		return DynamicSlotDecision{
			action:        .hold
			prev_capacity: prev
			new_capacity:  prev
			reason:        'headroom_exhausted'
		}
	}

	// 3. Scale DOWN directly to exact need (or explicit warm floor) past idle cooldown.
	warm := if c.cfg.warm_baseline_slots > min_s { c.cfg.warm_baseline_slots } else { min_s }
	idle_floor := if needed_demand > warm { needed_demand } else { warm }
	if prev > idle_floor {
		if c.in_direction_cooldown(true) {
			return DynamicSlotDecision{
				action:        .hold
				prev_capacity: prev
				new_capacity:  prev
				reason:        'shrink_failure_cooldown'
			}
		}
		c.idle_steps++
		cooldown := if c.cfg.idle_cooldown_steps > 0 { c.cfg.idle_cooldown_steps } else { u64(1) }
		if c.idle_steps >= cooldown {
			next_cap := idle_floor
			c.active_slot_capacity = next_cap
			c.idle_steps = 0
			c.scale_down_events++
			return DynamicSlotDecision{
				action:        .scale_down_idle
				prev_capacity: prev
				new_capacity:  next_cap
				reason:        'idle_cooldown'
			}
		}
	} else {
		c.idle_steps = 0
	}

	c.note_healthy_step()
	return DynamicSlotDecision{
		action:        .hold
		prev_capacity: prev
		new_capacity:  prev
		reason:        'steady'
	}
}

// resize_gdn_mgr_slots_dynamic grows or shrinks GdnStateManager slot capacity
// while preserving the conservation invariant (free_ids.len + active == max_slots)
// and never evicting an allocated slot. Returns the actual resulting max_slots.
fn resize_gdn_mgr_slots_dynamic(mut gm gdn.GdnStateManager, target_slots int) int {
	if target_slots <= 0 {
		return gm.max_slots
	}
	if target_slots > gm.max_slots {
		elems := if gm.state_elems > 0 { gm.state_elems } else { 16 }
		old_max := gm.max_slots
		for sid := old_max; sid < target_slots; sid++ {
			gm.slots << gdn.GdnSlotState{
				slot_id:          sid
				state_elems:      elems
				allocated:        false
				staged_mode:      gm.staged_mode
				conv_state:       []f32{len: elems}
				ssm_state:        []f32{len: elems}
				stage_conv_state: []f32{len: elems}
				stage_ssm_state:  []f32{len: elems}
				checkpoints:      map[int]gdn.GdnCheckpoint{}
				history:          []gdn.GdnCheckpoint{}
			}
			gm.free_ids << sid
		}
		gm.max_slots = target_slots
		if gm.bounded_resident && gm.resident_cap < target_slots {
			gm.resident_cap = target_slots
		}
		return gm.max_slots
	}
	if target_slots < gm.max_slots {
		// Never shrink past the highest currently-allocated slot id.
		mut highest_live := -1
		for i := 0; i < gm.slots.len; i++ {
			if gm.slots[i].allocated && i > highest_live {
				highest_live = i
			}
		}
		eff_target := if target_slots > highest_live + 1 {
			target_slots
		} else {
			highest_live + 1
		}
		if eff_target >= gm.max_slots {
			return gm.max_slots
		}
		gm.slots = gm.slots[..eff_target].clone()
		gm.free_ids = gm.free_ids.filter(it < eff_target)
		gm.max_slots = eff_target
		if gm.bounded_resident && gm.resident_cap > eff_target {
			gm.resident_cap = eff_target
		}
		return gm.max_slots
	}
	return gm.max_slots
}

// gdn_mgr_slot_conservation_ok verifies the slot conservation invariant:
// free_ids.len + active == max_slots and slots.len == max_slots.
fn gdn_mgr_slot_conservation_ok(gm &gdn.GdnStateManager) bool {
	if gm.max_slots != gm.slots.len {
		return false
	}
	mut active := 0
	for sl in gm.slots {
		if sl.allocated {
			active++
		}
	}
	return gm.free_ids.len + active == gm.max_slots
}

// release_backend_gdn_slot invokes the backend release hook (clearing device
// KV/verify/stage/unwrite state so dynamic shrink can reclaim the slot) and
// then returns slot_id to gdn_mgr.
fn (mut s Scheduler) release_backend_gdn_slot(slot_id int, job_id int, ctx string) {
	if slot_id < 0 {
		return
	}
	if rel_fn := s.on_release_slot {
		rel_fn(slot_id)
	}
	s.gdn_mgr.free_slot(slot_id) or {
		eprintln('[scheduler] WARN: free_slot failed job=${job_id} slot=${slot_id} ctx=${ctx}: ${err.msg()}')
	}
}

fn (mut s Scheduler) rollback_dynamic_slot_state(prev_cap int, prev_ups u64, prev_downs u64, rollback_backend bool, rollback_lp bool, prev_lp_cap int, rollback_aux bool, prev_aux_cap int) bool {
	s.dynamic_slots.rollback_events++
	mut ok := true
	if rollback_aux {
		if aux_hook := s.on_resize_aux_slots {
			rb_aux := aux_hook(prev_aux_cap) or {
				eprintln('[scheduler] ERROR: dynamic auto-slots aux rollback failed (${prev_aux_cap}): ${err}')
				ok = false
				prev_aux_cap
			}
			if rb_aux <= 0 || rb_aux < prev_aux_cap {
				eprintln('[scheduler] ERROR: dynamic auto-slots aux rollback returned ${rb_aux}, expected >= ${prev_aux_cap}')
				ok = false
			}
		}
	}
	if rollback_lp && prev_lp_cap > 0 {
		s.gdn_mgr.resize_loop_pass_pool(prev_lp_cap) or {
			eprintln('[scheduler] ERROR: dynamic auto-slots loop_pass_pool rollback failed (${prev_lp_cap}): ${err}')
			ok = false
		}
	}
	if rollback_backend {
		if hook := s.on_resize_slots {
			rb_cap := hook(prev_cap) or {
				eprintln('[scheduler] ERROR: dynamic auto-slots backend rollback failed (${prev_cap}): ${err}')
				ok = false
				prev_cap
			}
			if rb_cap > 0 && rb_cap != prev_cap {
				eprintln('[scheduler] ERROR: dynamic auto-slots backend rollback returned ${rb_cap}, expected ${prev_cap}')
				ok = false
			}
		}
	}
	actual_rb := resize_gdn_mgr_slots_dynamic(mut s.gdn_mgr, prev_cap)
	if actual_rb != prev_cap || !gdn_mgr_slot_conservation_ok(&s.gdn_mgr) {
		eprintln('[scheduler] ERROR: dynamic auto-slots gdn_mgr rollback failed (got=${actual_rb}, expected=${prev_cap}, free=${s.gdn_mgr.free_ids.len}, slots=${s.gdn_mgr.slots.len})')
		ok = false
	}
	s.dynamic_slots.active_slot_capacity = if actual_rb > 0 { actual_rb } else { prev_cap }
	s.dynamic_slots.scale_up_events = prev_ups
	s.dynamic_slots.scale_down_events = prev_downs
	return ok
}

// configure_dynamic_slots enables or tunes the bidirectional dynamic slot
// controller on the scheduler.
pub fn (mut s Scheduler) configure_dynamic_slots(cfg DynamicSlotConfig) {
	cur := if s.dynamic_slots.active_slot_capacity > 0 {
		s.dynamic_slots.active_slot_capacity
	} else if s.gdn_mgr.max_slots > 0 {
		s.gdn_mgr.max_slots
	} else {
		1
	}
	s.dynamic_slots = new_dynamic_slot_controller(cur, cfg)
}

// set_slot_resize_hook attaches a backend callback (e.g. NemoChonk GPU slot
// grow/shrink) that executes whenever dynamic_slots scales capacity UP or DOWN.
pub fn (mut s Scheduler) set_slot_resize_hook(hook SlotResizeFn, sync_cfg_store bool) {
	s.on_resize_slots = hook
	s.sync_cfg_store_on_scale = sync_cfg_store
	s.dynamic_slots.cfg.enabled = true
}

// set_slot_release_hook registers a backend callback invoked when a slot is
// released (e.g. resetting device KV lengths on job finish so dynamic shrink
// is never blocked by stale finished slots).
pub fn (mut s Scheduler) set_slot_release_hook(hook SlotReleaseFn) {
	s.on_release_slot = hook
}

// set_aux_slot_resize_hook registers a backend callback to resize auxiliary
// per-slot pools (e.g. DraftWindowRuntime snapshots) alongside dynamic slots.
pub fn (mut s Scheduler) set_aux_slot_resize_hook(hook AuxSlotResizeFn) {
	s.on_resize_aux_slots = hook
}

// active_slot_capacity returns the live dynamic slot capacity currently active.
pub fn (s &Scheduler) active_slot_capacity() int {
	if s.dynamic_slots.active_slot_capacity > 0 {
		return s.dynamic_slots.active_slot_capacity
	}
	if s.gdn_mgr.max_slots > 0 {
		return s.gdn_mgr.max_slots
	}
	return 1
}

// evaluate_dynamic_slots evaluates bidirectional slot scaling using live
// concurrency, KV page budget, NVML VRAM, and host RAM headroom, then applies
// the resize to both the backend hook (if wired) and gdn_mgr.
pub fn (mut s Scheduler) evaluate_dynamic_slots(waiting_jobs int, free_kv_pages int, nvml telemetry.NvmlSample, free_ram_bytes u64, total_ram_bytes u64) DynamicSlotDecision {
	mut active_jobs := 0
	mut max_seq_len := 0
	for j in s.jobs {
		if !j.finished && !j.cancelled && !j.faulted {
			active_jobs++
			if j.seq_len > max_seq_len {
				max_seq_len = j.seq_len
			}
		}
	}
	mut ps := 256
	mut chunk_sz := 0
	if s.cfg_store != unsafe { nil } {
		rcfg := s.cfg_store.snapshot()
		if rcfg.page_size > 0 {
			ps = rcfg.page_size
		}
		if rcfg.chunk_size > 0 {
			chunk_sz = rcfg.chunk_size
		}
	}
	est_tokens := if active_jobs > 0 && max_seq_len > 0 { max_seq_len } else { chunk_sz }
	pages_per_slot := if est_tokens > 0 { (est_tokens + ps - 1) / ps + 1 } else { 1 }
	mut free_vram := u64(0)
	mut total_vram := u64(0)
	if nvml.available && nvml.vram_total_mib > 0 {
		total_vram = nvml.vram_total_mib * 1024 * 1024
		used_vram := nvml.vram_used_mib * 1024 * 1024
		free_vram = if total_vram > used_vram { total_vram - used_vram } else { u64(0) }
	}
	snap := DynamicSlotSnapshot{
		active_jobs:      active_jobs
		waiting_jobs:     waiting_jobs
		reserved_slots:   if s.gdn_mgr.bounded_resident { 1 } else { 0 }
		free_vram_bytes:  free_vram
		total_vram_bytes: total_vram
		free_ram_bytes:   free_ram_bytes
		total_ram_bytes:  total_ram_bytes
		free_kv_pages:    free_kv_pages
		pages_per_slot:   pages_per_slot
	}
	return s.apply_dynamic_slot_snapshot(snap)
}

// next_idle_wakeup_deadline_ns returns the earliest positive deadline (0 if both <= 0).
fn next_idle_wakeup_deadline_ns(timeout_dl i64, reclaim_dl i64) i64 {
	if timeout_dl > 0 && reclaim_dl > 0 {
		return if timeout_dl < reclaim_dl { timeout_dl } else { reclaim_dl }
	}
	if timeout_dl > 0 {
		return timeout_dl
	}
	if reclaim_dl > 0 {
		return reclaim_dl
	}
	return 0
}

// reclaim_idle_dynamic_slots releases surplus GPU slots down to the exact idle floor
// once the server remains continuously idle past idle_reclaim_grace_ms (<= 0 reclaims
// immediately). Returns the monotonic wakeup deadline ns when waiting out the grace
// window, or 0 when disabled, busy, already at floor, cooling down, or reclaimed.
fn (mut o OwnerLoop) reclaim_idle_dynamic_slots() i64 {
	if o.sched == unsafe { nil } {
		return 0
	}
	if !unsafe { o.sched.dynamic_slots.cfg.enabled } {
		unsafe {
			o.sched.dynamic_slots.idle_since_ns = 0
		}
		return 0
	}
	if o.pending.len > 0 || o.waiting.len > 0 {
		unsafe {
			o.sched.dynamic_slots.idle_since_ns = 0
		}
		return 0
	}
	for j in unsafe { o.sched.jobs } {
		if !j.finished && !j.cancelled && !j.faulted {
			unsafe {
				o.sched.dynamic_slots.idle_since_ns = 0
			}
			return 0
		}
	}
	cs := unsafe { o.sched.cfg_store }
	if cs != unsafe { nil } && !unsafe { cs.snapshot().swarm_dynamic_batch_enabled } {
		unsafe {
			o.sched.dynamic_slots.idle_since_ns = 0
		}
		return 0
	}
	min_s := if unsafe { o.sched.dynamic_slots.cfg.min_slots } > 0 {
		unsafe { o.sched.dynamic_slots.cfg.min_slots }
	} else {
		1
	}
	eff_min := if unsafe { o.sched.gdn_mgr.bounded_resident } && min_s < 2 { 2 } else { min_s }
	warm := unsafe { o.sched.dynamic_slots.cfg.warm_baseline_slots }
	floor := if warm > eff_min { warm } else { eff_min }
	if unsafe { o.sched.active_slot_capacity() } <= floor {
		unsafe {
			o.sched.dynamic_slots.idle_since_ns = 0
		}
		return 0
	}
	if unsafe { o.sched.dynamic_slots.in_direction_cooldown(true) } {
		unsafe {
			o.sched.dynamic_slots.idle_since_ns = 0
		}
		return 0
	}
	grace_ms := unsafe { o.sched.dynamic_slots.cfg.idle_reclaim_grace_ms }
	if grace_ms > 0 {
		now_ns := time.sys_mono_now()
		mut since_ns := unsafe { o.sched.dynamic_slots.idle_since_ns }
		if since_ns <= 0 {
			since_ns = now_ns
			unsafe {
				o.sched.dynamic_slots.idle_since_ns = since_ns
			}
		}
		max_i64 := i64(0x7fff_ffff_ffff_ffff)
		ms_ns := i64(time.millisecond)
		deadline_ns := if since_ns >= max_i64 || grace_ms > (max_i64 - since_ns) / ms_ns {
			max_i64
		} else {
			since_ns + grace_ms * ms_ns
		}
		if now_ns < deadline_ns {
			return deadline_ns
		}
	}
	unsafe {
		o.sched.dynamic_slots.idle_since_ns = 0
	}
	cooldown := if unsafe { o.sched.dynamic_slots.cfg.idle_cooldown_steps } > 0 {
		unsafe { o.sched.dynamic_slots.cfg.idle_cooldown_steps }
	} else {
		u64(1)
	}
	unsafe {
		o.sched.dynamic_slots.idle_steps = cooldown
	}
	nvml_samp := o.read_nvml_sample_cached()
	ram_avail, ram_total := o.read_host_ram_cached()
	page_budget := o.page_budget_snapshot()
	waiting := o.waiting.len
	dec := unsafe {
		o.sched.evaluate_dynamic_slots(waiting, page_budget, nvml_samp, ram_avail, ram_total)
	}
	if dec.action == .hold && dec.reason == 'rollback_failed' {
		eprintln('[scheduler] ERROR: idle dynamic slot reclaim rollback failed (${dec.prev_capacity} -> ${dec.new_capacity})')
	}
	return 0
}

// apply_dynamic_slot_snapshot runs DynamicSlotController.evaluate on an
// explicit snapshot and reconciles backend GPU slots + gdn_mgr + ConfigStore.
pub fn (mut s Scheduler) apply_dynamic_slot_snapshot(snap DynamicSlotSnapshot) DynamicSlotDecision {
	// Ensure bounded_resident never drops below 2 slots (slot 0 is reserved for side-lane).
	if s.gdn_mgr.bounded_resident && s.dynamic_slots.cfg.min_slots < 2 {
		s.dynamic_slots.cfg.min_slots = 2
	}
	eff_snap := if s.gdn_mgr.bounded_resident && snap.reserved_slots < 1 {
		DynamicSlotSnapshot{
			...snap
			reserved_slots: 1
		}
	} else {
		snap
	}
	prev_ups := s.dynamic_slots.scale_up_events
	prev_downs := s.dynamic_slots.scale_down_events
	dec := s.dynamic_slots.evaluate(eff_snap)
	if dec.action == .hold || dec.new_capacity == dec.prev_capacity {
		return dec
	}
	prev_cap := dec.prev_capacity
	is_shrink := dec.new_capacity < prev_cap
	is_grow := dec.new_capacity > prev_cap
	mut applied_cap := dec.new_capacity
	mut backend_changed := false
	// Shrink gdn_mgr BEFORE backend GPU shrink so newly allocated trailing slots
	// are never torn down before their first prefill; grow backend FIRST.
	if is_shrink {
		actual_gdn := resize_gdn_mgr_slots_dynamic(mut s.gdn_mgr, applied_cap)
		if !gdn_mgr_slot_conservation_ok(&s.gdn_mgr) {
			s.dynamic_slots.active_slot_capacity = s.gdn_mgr.max_slots
			s.dynamic_slots.scale_up_events = prev_ups
			s.dynamic_slots.scale_down_events = prev_downs
			s.dynamic_slots.rollback_events++
			s.dynamic_slots.record_resize_failure(true)
			return DynamicSlotDecision{
				action:        .hold
				prev_capacity: prev_cap
				new_capacity:  s.gdn_mgr.max_slots
				reason:        'gdn_conservation_failed'
			}
		}
		if actual_gdn > 0 {
			applied_cap = actual_gdn
		}
		if applied_cap >= prev_cap {
			s.dynamic_slots.active_slot_capacity = applied_cap
			s.dynamic_slots.scale_up_events = prev_ups
			s.dynamic_slots.scale_down_events = prev_downs
			return DynamicSlotDecision{
				action:        .hold
				prev_capacity: prev_cap
				new_capacity:  applied_cap
				reason:        'live_gdn_slot_floor'
			}
		}
	}
	if hook := s.on_resize_slots {
		backend_cap := hook(applied_cap) or {
			eprintln('[scheduler] WARN: dynamic auto-slots resize ${prev_cap} -> ${applied_cap} failed (${dec.reason}): ${err}')
			mut fail_reason := 'backend_resize_failed'
			if is_shrink {
				if !s.rollback_dynamic_slot_state(prev_cap, prev_ups, prev_downs, false, false,
					0, false, 0) {
					eprintln('[scheduler] ERROR: dynamic auto-slots rollback failed after backend_resize_failed (${prev_cap} -> ${applied_cap})')
					fail_reason = 'rollback_failed'
				}
			} else {
				s.dynamic_slots.active_slot_capacity = prev_cap
				s.dynamic_slots.scale_up_events = prev_ups
				s.dynamic_slots.scale_down_events = prev_downs
				s.dynamic_slots.rollback_events++
			}
			s.dynamic_slots.record_resize_failure(is_shrink)
			return DynamicSlotDecision{
				action:        .hold
				prev_capacity: prev_cap
				new_capacity:  s.dynamic_slots.active_slot_capacity
				reason:        fail_reason
			}
		}
		if backend_cap > 0 {
			applied_cap = backend_cap
		}
		backend_changed = applied_cap != prev_cap
		// Reconcile gdn_mgr to backend's actual returned capacity on EVERY branch
		// (shrink clamp, partial grow, full grow, or full shrink).
		if s.gdn_mgr.max_slots != applied_cap {
			reconciled := resize_gdn_mgr_slots_dynamic(mut s.gdn_mgr, applied_cap)
			if reconciled != applied_cap || !gdn_mgr_slot_conservation_ok(&s.gdn_mgr) {
				eprintln('[scheduler] ERROR: dynamic auto-slots gdn_mgr reconcile failed (backend=${applied_cap}, gdn=${reconciled})')
				mut fail_reason := 'gdn_reconcile_failed'
				if !s.rollback_dynamic_slot_state(prev_cap, prev_ups, prev_downs, backend_changed,
					false, 0, false, 0) {
					eprintln('[scheduler] ERROR: dynamic auto-slots rollback failed after gdn_reconcile_failed (${prev_cap} -> ${applied_cap})')
					fail_reason = 'rollback_failed'
				}
				s.dynamic_slots.record_resize_failure(is_shrink)
				return DynamicSlotDecision{
					action:        .hold
					prev_capacity: prev_cap
					new_capacity:  s.dynamic_slots.active_slot_capacity
					reason:        fail_reason
				}
			}
		}
	} else if is_grow {
		actual_gdn := resize_gdn_mgr_slots_dynamic(mut s.gdn_mgr, applied_cap)
		if actual_gdn != applied_cap || !gdn_mgr_slot_conservation_ok(&s.gdn_mgr) {
			s.dynamic_slots.active_slot_capacity = s.gdn_mgr.max_slots
			s.dynamic_slots.scale_up_events = prev_ups
			s.dynamic_slots.scale_down_events = prev_downs
			s.dynamic_slots.rollback_events++
			s.dynamic_slots.record_resize_failure(false)
			return DynamicSlotDecision{
				action:        .hold
				prev_capacity: prev_cap
				new_capacity:  s.gdn_mgr.max_slots
				reason:        'gdn_grow_failed'
			}
		}
	}
	if !gdn_mgr_slot_conservation_ok(&s.gdn_mgr) {
		mut fail_reason := 'gdn_conservation_failed'
		if !s.rollback_dynamic_slot_state(prev_cap, prev_ups, prev_downs, backend_changed,
			false, 0, false, 0) {
			eprintln('[scheduler] ERROR: dynamic auto-slots rollback failed after gdn_conservation_failed (${prev_cap} -> ${applied_cap})')
			fail_reason = 'rollback_failed'
		}
		s.dynamic_slots.record_resize_failure(is_shrink)
		return DynamicSlotDecision{
			action:        .hold
			prev_capacity: prev_cap
			new_capacity:  s.dynamic_slots.active_slot_capacity
			reason:        fail_reason
		}
	}
	// Never report .scale_down_* or .scale_up (or increment counters) when the
	// actual reconciled capacity did not move in the requested direction.
	if (is_shrink && applied_cap >= prev_cap) || (is_grow && applied_cap <= prev_cap) {
		s.dynamic_slots.active_slot_capacity = applied_cap
		s.dynamic_slots.scale_up_events = prev_ups
		s.dynamic_slots.scale_down_events = prev_downs
		hold_reason := if is_shrink { 'backend_clamped_floor' } else { 'backend_clamped_ceiling' }
		return DynamicSlotDecision{
			action:        .hold
			prev_capacity: prev_cap
			new_capacity:  applied_cap
			reason:        hold_reason
		}
	}
	mut lp_changed := false
	prev_lp_cap := s.gdn_mgr.loop_pass_pool.max_passes
	if prev_lp_cap > 0 && applied_cap > 0 {
		s.gdn_mgr.resize_loop_pass_pool(applied_cap) or {
			eprintln('[scheduler] WARN: dynamic auto-slots loop_pass_pool resize failed (${applied_cap}): ${err}')
			mut fail_reason := 'loop_pass_pool_resize_failed'
			if !s.rollback_dynamic_slot_state(prev_cap, prev_ups, prev_downs, backend_changed,
				false, 0, false, 0) {
				eprintln('[scheduler] ERROR: dynamic auto-slots rollback failed after loop_pass_pool_resize_failed (${prev_cap} -> ${applied_cap})')
				fail_reason = 'rollback_failed'
			}
			s.dynamic_slots.record_resize_failure(is_shrink)
			return DynamicSlotDecision{
				action:        .hold
				prev_capacity: prev_cap
				new_capacity:  s.dynamic_slots.active_slot_capacity
				reason:        fail_reason
			}
		}
		lp_changed = true
	}
	mut aux_needs_rollback := false
	if aux_hook := s.on_resize_aux_slots {
		aux_cap := aux_hook(applied_cap) or {
			eprintln('[scheduler] WARN: dynamic auto-slots aux resize failed (${applied_cap}): ${err}')
			mut fail_reason := 'aux_resize_failed'
			if !s.rollback_dynamic_slot_state(prev_cap, prev_ups, prev_downs, backend_changed,
				lp_changed, prev_lp_cap, false, 0) {
				eprintln('[scheduler] ERROR: dynamic auto-slots rollback failed after aux_resize_failed (${prev_cap} -> ${applied_cap})')
				fail_reason = 'rollback_failed'
			}
			s.dynamic_slots.record_resize_failure(is_shrink)
			return DynamicSlotDecision{
				action:        .hold
				prev_capacity: prev_cap
				new_capacity:  s.dynamic_slots.active_slot_capacity
				reason:        fail_reason
			}
		}
		if aux_cap <= 0 || aux_cap < applied_cap {
			eprintln('[scheduler] WARN: dynamic auto-slots aux resize returned ${aux_cap}, expected >= ${applied_cap}')
			mut fail_reason := 'aux_resize_mismatch'
			if !s.rollback_dynamic_slot_state(prev_cap, prev_ups, prev_downs, backend_changed,
				lp_changed, prev_lp_cap, true, prev_cap) {
				eprintln('[scheduler] ERROR: dynamic auto-slots rollback failed after aux_resize_mismatch (${prev_cap} -> ${applied_cap})')
				fail_reason = 'rollback_failed'
			}
			s.dynamic_slots.record_resize_failure(is_shrink)
			return DynamicSlotDecision{
				action:        .hold
				prev_capacity: prev_cap
				new_capacity:  s.dynamic_slots.active_slot_capacity
				reason:        fail_reason
			}
		}
		// Only skip aux rollback when a grow-only aux pool strictly exceeded applied_cap
		// and already covers prev_cap (aux_cap > applied_cap && aux_cap >= prev_cap).
		aux_needs_rollback = !(aux_cap > applied_cap && aux_cap >= prev_cap)
	}
	if s.sync_cfg_store_on_scale && s.cfg_store != unsafe { nil } && applied_cap != prev_cap {
		cur_cfg := unsafe { s.cfg_store.snapshot() }
		if cur_cfg.max_batch_size != applied_cap {
			unsafe {
				_ = s.cfg_store.reallocate_capacity(applied_cap, cur_cfg.max_seq_len,
					cur_cfg.total_kv_tokens) or {
					eprintln('[scheduler] WARN: dynamic auto-slots cfg_store sync failed: ${err}')
					mut fail_reason := 'cfg_store_resize_failed'
					if !s.rollback_dynamic_slot_state(prev_cap, prev_ups, prev_downs, backend_changed,
						lp_changed, prev_lp_cap, aux_needs_rollback, prev_cap) {
						eprintln('[scheduler] ERROR: dynamic auto-slots rollback failed after cfg_store_resize_failed (${prev_cap} -> ${applied_cap})')
						fail_reason = 'rollback_failed'
					}
					s.dynamic_slots.record_resize_failure(is_shrink)
					return DynamicSlotDecision{
						action:        .hold
						prev_capacity: prev_cap
						new_capacity:  s.dynamic_slots.active_slot_capacity
						reason:        fail_reason
					}
				}
			}
		}
	}
	s.dynamic_slots.active_slot_capacity = applied_cap
	if applied_cap != prev_cap {
		s.dynamic_slots.reset_failure_backoff(is_shrink)
		s.dynamic_slots.healthy_steps = 0
		dir := if applied_cap > prev_cap { 'UP' } else { 'DOWN' }
		println('[scheduler] dynamic auto-slots: scaled ${dir} active_slot_capacity ${prev_cap} -> ${applied_cap} (active=${snap.active_jobs}, waiting=${snap.waiting_jobs}, reason=${dec.reason})')
	}
	return DynamicSlotDecision{
		action:        dec.action
		prev_capacity: prev_cap
		new_capacity:  applied_cap
		reason:        dec.reason
	}
}
