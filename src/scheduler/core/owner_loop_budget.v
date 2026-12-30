// Monotonic deadline anchor, intrusive splay timeout tree, and integer rlimit
// budgeting state for the single-owner scheduler loop.
// Uses pure index-based nodes (zero per-tick heap allocations) with
// deterministic (deadline_ns, seq) ordering and TTL-cached config snapshots.
module core

import config
import scheduler.infra
import sys
import time

struct MonotonicClockAnchor {
mut:
	wall_ms_origin i64
	mono_ns_origin i64
	anchored       bool
}

fn new_monotonic_clock_anchor_at(wall_ms i64, mono_ns i64) MonotonicClockAnchor {
	return MonotonicClockAnchor{
		wall_ms_origin: wall_ms
		mono_ns_origin: mono_ns
		anchored:       true
	}
}

fn (a &MonotonicClockAnchor) wall_ms_to_mono_ns(wall_ms i64) i64 {
	return a.mono_ns_origin + (wall_ms - a.wall_ms_origin) * 1_000_000
}

fn (mut a MonotonicClockAnchor) ensure_anchored(now_mono_ns i64) {
	if !a.anchored {
		a.wall_ms_origin = time.now().unix_milli()
		a.mono_ns_origin = now_mono_ns
		a.anchored = true
	}
}

fn (mut a MonotonicClockAnchor) resolve_deadline_ns(deadline_ns i64, deadline_ms i64, now_mono_ns i64) i64 {
	if deadline_ns > 0 {
		return deadline_ns
	}
	if deadline_ms > 0 {
		a.ensure_anchored(now_mono_ns)
		return a.wall_ms_to_mono_ns(deadline_ms)
	}
	return 0
}

struct TimeoutNode {
mut:
	parent      int = -1
	left        int = -1
	right       int = -1
	deadline_ns i64
	seq         u64
	job_id      int
	in_use      bool
}

const owner_timeout_tree_max_nodes = 16384

// OwnerTimeoutTree is an index-based intrusive splay tree keyed by
// (deadline_ns, seq) for O(log n) amortized insert/cancel/expire with zero
// per-tick heap allocations and deterministic tie-breaking.
struct OwnerTimeoutTree {
mut:
	nodes       []TimeoutNode
	free_nodes  []int
	job_to_node map[int]int
	root        int = -1
	next_seq    u64
	active      int
}

fn new_owner_timeout_tree(initial_cap int) OwnerTimeoutTree {
	raw_cap := if initial_cap > 0 { initial_cap } else { 64 }
	cap_eff := if raw_cap > owner_timeout_tree_max_nodes {
		owner_timeout_tree_max_nodes
	} else {
		raw_cap
	}
	mut nodes := []TimeoutNode{cap: cap_eff}
	mut free_nodes := []int{cap: cap_eff}
	for i := cap_eff - 1; i >= 0; i-- {
		nodes << TimeoutNode{}
		free_nodes << i
	}
	return OwnerTimeoutTree{
		nodes:       nodes
		free_nodes:  free_nodes
		job_to_node: map[int]int{}
		root:        -1
	}
}

fn timeout_key_less(d1 i64, s1 u64, d2 i64, s2 u64) bool {
	if d1 != d2 {
		return d1 < d2
	}
	return s1 < s2
}

fn (mut t OwnerTimeoutTree) alloc_node(job_id int, deadline_ns i64) int {
	mut idx := -1
	if t.free_nodes.len > 0 {
		idx = t.free_nodes.pop()
	} else if t.nodes.len < owner_timeout_tree_max_nodes {
		idx = t.nodes.len
		t.nodes << TimeoutNode{}
	} else {
		eprintln('[owner_loop] WARN: OwnerTimeoutTree node cap (${owner_timeout_tree_max_nodes}) reached; refusing job=${job_id}')
		return -1
	}
	seq := t.next_seq
	t.next_seq++
	t.nodes[idx] = TimeoutNode{
		parent:      -1
		left:        -1
		right:       -1
		deadline_ns: deadline_ns
		seq:         seq
		job_id:      job_id
		in_use:      true
	}
	return idx
}

fn (mut t OwnerTimeoutTree) rotate_left(x int) {
	y := t.nodes[x].right
	if y < 0 {
		return
	}
	t.nodes[x].right = t.nodes[y].left
	if t.nodes[y].left >= 0 {
		t.nodes[t.nodes[y].left].parent = x
	}
	p := t.nodes[x].parent
	t.nodes[y].parent = p
	if p < 0 {
		t.root = y
	} else if x == t.nodes[p].left {
		t.nodes[p].left = y
	} else {
		t.nodes[p].right = y
	}
	t.nodes[y].left = x
	t.nodes[x].parent = y
}

fn (mut t OwnerTimeoutTree) rotate_right(x int) {
	y := t.nodes[x].left
	if y < 0 {
		return
	}
	t.nodes[x].left = t.nodes[y].right
	if t.nodes[y].right >= 0 {
		t.nodes[t.nodes[y].right].parent = x
	}
	p := t.nodes[x].parent
	t.nodes[y].parent = p
	if p < 0 {
		t.root = y
	} else if x == t.nodes[p].right {
		t.nodes[p].right = y
	} else {
		t.nodes[p].left = y
	}
	t.nodes[y].right = x
	t.nodes[x].parent = y
}

fn (mut t OwnerTimeoutTree) splay(x int) {
	for x >= 0 && t.nodes[x].parent >= 0 {
		p := t.nodes[x].parent
		g := t.nodes[p].parent
		if g < 0 {
			if x == t.nodes[p].left {
				t.rotate_right(p)
			} else {
				t.rotate_left(p)
			}
		} else if x == t.nodes[p].left && p == t.nodes[g].left {
			t.rotate_right(g)
			t.rotate_right(p)
		} else if x == t.nodes[p].right && p == t.nodes[g].right {
			t.rotate_left(g)
			t.rotate_left(p)
		} else if x == t.nodes[p].right && p == t.nodes[g].left {
			t.rotate_left(p)
			t.rotate_right(g)
		} else {
			t.rotate_right(p)
			t.rotate_left(g)
		}
	}
}

fn (mut t OwnerTimeoutTree) insert(job_id int, deadline_ns i64) {
	if deadline_ns <= 0 {
		return
	}
	if job_id in t.job_to_node {
		t.cancel(job_id)
	}
	idx := t.alloc_node(job_id, deadline_ns)
	if idx < 0 {
		return
	}
	t.job_to_node[job_id] = idx
	t.active++
	if t.root < 0 {
		t.root = idx
		return
	}
	mut cur := t.root
	mut parent := -1
	mut go_left := false
	nd := t.nodes[idx].deadline_ns
	ns := t.nodes[idx].seq
	for cur >= 0 {
		parent = cur
		if timeout_key_less(nd, ns, t.nodes[cur].deadline_ns, t.nodes[cur].seq) {
			go_left = true
			cur = t.nodes[cur].left
		} else {
			go_left = false
			cur = t.nodes[cur].right
		}
	}
	t.nodes[idx].parent = parent
	if go_left {
		t.nodes[parent].left = idx
	} else {
		t.nodes[parent].right = idx
	}
	t.splay(idx)
}

fn (mut t OwnerTimeoutTree) remove_node(idx int) {
	t.splay(idx)
	l := t.nodes[idx].left
	r := t.nodes[idx].right
	if l >= 0 {
		t.nodes[l].parent = -1
	}
	if r >= 0 {
		t.nodes[r].parent = -1
	}
	if l < 0 {
		t.root = r
	} else if r < 0 {
		t.root = l
	} else {
		mut max_l := l
		for t.nodes[max_l].right >= 0 {
			max_l = t.nodes[max_l].right
		}
		t.root = l
		t.splay(max_l)
		t.nodes[max_l].right = r
		t.nodes[r].parent = max_l
	}
	jid := t.nodes[idx].job_id
	t.job_to_node.delete(jid)
	t.nodes[idx] = TimeoutNode{}
	t.free_nodes << idx
	if t.active > 0 {
		t.active--
	}
}

fn (mut t OwnerTimeoutTree) cancel(job_id int) bool {
	idx := t.job_to_node[job_id] or { return false }
	if idx < 0 || idx >= t.nodes.len || !t.nodes[idx].in_use {
		t.job_to_node.delete(job_id)
		return false
	}
	t.remove_node(idx)
	return true
}

fn (mut t OwnerTimeoutTree) pop_expired(now_mono_ns i64, mut out []int) int {
	out.clear()
	for t.root >= 0 {
		mut min_idx := t.root
		for t.nodes[min_idx].left >= 0 {
			min_idx = t.nodes[min_idx].left
		}
		t.splay(min_idx)
		if t.nodes[min_idx].deadline_ns > now_mono_ns {
			break
		}
		jid := t.nodes[min_idx].job_id
		t.remove_node(min_idx)
		out << jid
	}
	return out.len
}

fn (mut t OwnerTimeoutTree) clear() {
	for i := 0; i < t.nodes.len; i++ {
		if t.nodes[i].in_use {
			t.nodes[i] = TimeoutNode{}
			t.free_nodes << i
		}
	}
	t.job_to_node.clear()
	t.root = -1
	t.active = 0
}

// next_deadline_ns returns the earliest active monotonic deadline, or 0 if empty.
fn (t &OwnerTimeoutTree) next_deadline_ns() i64 {
	if t.root < 0 {
		return 0
	}
	mut cur := t.root
	for t.nodes[cur].left >= 0 {
		cur = t.nodes[cur].left
	}
	return t.nodes[cur].deadline_ns
}

// PendingSpawn tracks an in-flight asynchronous helper spawn tied to a job turn
// so suspension and loop teardown abort and drop every orphan deterministically.
pub struct PendingSpawn {
pub:
	spawn_id u64
	job_id   int
	turn_id  u64
	abort_fn ?fn ()
pub mut:
	cancelled bool
}

// RetryDelayEntry holds a delayed retry fenced by the owning job's turn_id.
pub struct RetryDelayEntry {
pub:
	retry_id   u64
	job_id     int
	turn_id    u64
	fire_at_ns i64
	retry_fn   ?fn ()
}

pub const max_pending_spawns = 256
pub const max_disk_flush_retries = 3
pub const disk_flush_retry_backoff_ns = i64(50_000_000)

// TurnSuspensionState enforces flush-before-cancel turn suspension, PendingSpawn
// teardown cleanup, and turn_id-fenced stale retry dropping on OwnerLoop.
pub struct TurnSuspensionState {
pub mut:
	job_turns                    map[int]u64
	suspended_jobs               map[int]bool
	pending_spawns               []PendingSpawn
	pending_retries              []RetryDelayEntry
	flushed_count                u64
	cancelled_spawns_count       u64
	dropped_stale_retries_count  u64
	fired_retries_count          u64
	disk_flush_retry_attempts    int
	disk_flush_retry_pending     bool
	disk_flush_retry_seq         u64
	disk_flush_retries_exhausted u64
}

pub fn new_turn_suspension_state() TurnSuspensionState {
	mut turns := map[int]u64{}
	turns[0] = 1
	return TurnSuspensionState{
		job_turns:       turns
		suspended_jobs:  map[int]bool{}
		pending_spawns:  []PendingSpawn{}
		pending_retries: []RetryDelayEntry{}
	}
}

pub fn (mut s TurnSuspensionState) advance_turn(job_id int) u64 {
	next := (s.job_turns[job_id] or { u64(0) }) + 1
	s.job_turns[job_id] = next
	s.suspended_jobs.delete(job_id)
	return next
}

pub fn (s &TurnSuspensionState) current_turn(job_id int) u64 {
	return s.job_turns[job_id] or { u64(0) }
}

pub fn (mut s TurnSuspensionState) register_pending_spawn(spawn_id u64, job_id int, turn_id u64, abort_fn ?fn ()) {
	if s.pending_spawns.len >= max_pending_spawns {
		eprintln('[scheduler] ERROR: pending_spawns capacity limit (${max_pending_spawns}) reached; aborting spawn_id=${spawn_id} job=${job_id}')
		if cb := abort_fn {
			cb()
		}
		s.cancelled_spawns_count++
		return
	}
	s.pending_spawns << PendingSpawn{
		spawn_id: spawn_id
		job_id:   job_id
		turn_id:  turn_id
		abort_fn: abort_fn
	}
}

// cleanup_pending_spawns aborts and removes pending spawns for `job_id`,
// or for every job when `job_id < 0` (full teardown sweep).
pub fn (mut s TurnSuspensionState) cleanup_pending_spawns(job_id int) int {
	if s.pending_spawns.len == 0 {
		return 0
	}
	mut kept := []PendingSpawn{cap: s.pending_spawns.len}
	mut to_abort := []PendingSpawn{}
	for mut sp in s.pending_spawns {
		if job_id < 0 || sp.job_id == job_id {
			sp.cancelled = true
			to_abort << sp
		} else {
			kept << sp
		}
	}
	s.pending_spawns = kept
	for sp in to_abort {
		if cb := sp.abort_fn {
			cb()
		}
	}
	s.cancelled_spawns_count += u64(to_abort.len)
	return to_abort.len
}

// schedule_retry queues a delayed retry fenced by `turn_id`. Stale or suspended
// turns are dropped immediately and counted without scheduling.
pub fn (mut s TurnSuspensionState) schedule_retry(retry_id u64, job_id int, turn_id u64, fire_at_ns i64, retry_fn ?fn ()) bool {
	if turn_id == 0 || turn_id != s.current_turn(job_id) || s.suspended_jobs[job_id] {
		s.dropped_stale_retries_count++
		return false
	}
	s.pending_retries << RetryDelayEntry{
		retry_id:   retry_id
		job_id:     job_id
		turn_id:    turn_id
		fire_at_ns: fire_at_ns
		retry_fn:   retry_fn
	}
	return true
}

// drop_stale_retries_for_job removes stale or suspended retries belonging only
// to `job_id` without executing callbacks for any job.
pub fn (mut s TurnSuspensionState) drop_stale_retries_for_job(job_id int) int {
	if s.pending_retries.len == 0 {
		return 0
	}
	mut kept := []RetryDelayEntry{cap: s.pending_retries.len}
	mut dropped := 0
	for entry in s.pending_retries {
		if entry.job_id == job_id
			&& (entry.turn_id != s.current_turn(job_id) || s.suspended_jobs[job_id]) {
			dropped++
			continue
		}
		kept << entry
	}
	s.pending_retries = kept
	s.dropped_stale_retries_count += u64(dropped)
	return dropped
}

// drain_due_retries drops stale/suspended entries immediately and fires due
// entries matching the job's live turn_id.
pub fn (mut s TurnSuspensionState) drain_due_retries(now_mono_ns i64) int {
	if s.pending_retries.len == 0 {
		return 0
	}
	mut kept := []RetryDelayEntry{cap: s.pending_retries.len}
	mut to_fire := []RetryDelayEntry{}
	for entry in s.pending_retries {
		if entry.turn_id != s.current_turn(entry.job_id) || s.suspended_jobs[entry.job_id] {
			s.dropped_stale_retries_count++
			continue
		}
		if entry.fire_at_ns <= now_mono_ns {
			to_fire << entry
		} else {
			kept << entry
		}
	}
	s.pending_retries = kept
	for entry in to_fire {
		if cb := entry.retry_fn {
			cb()
		}
	}
	s.fired_retries_count += u64(to_fire.len)
	return to_fire.len
}

pub fn (mut s TurnSuspensionState) clear_all() {
	cleaned := s.cleanup_pending_spawns(-1)
	if cleaned > 0 {
		eprintln('[scheduler] teardown cancelled ${cleaned} pending spawn(s) (total=${s.cancelled_spawns_count}, fired_retries=${s.fired_retries_count})')
	}
	if s.pending_retries.len > 0 {
		s.dropped_stale_retries_count += u64(s.pending_retries.len)
		s.pending_retries.clear()
	}
	s.job_turns.clear()
	s.suspended_jobs.clear()
	s.disk_flush_retry_pending = false
	s.disk_flush_retry_attempts = 0
}

fn (mut o OwnerLoop) register_nvml_sampler_spawn() {
	mut loop_ref := unsafe { &o }
	o.turn_ctrl.register_pending_spawn(1, 0, 0, fn [mut loop_ref] () {
		select {
			loop_ref.nvml_sampler_stop <- true {
			}
			else {
			}
		}
	})
}

// schedule_disk_flush_retry enqueues a bounded, deduplicated retry on the
// loop-level system turn (job_id = 0, never marked suspended) so transient
// flush_pending_disk_persistence failures recover on subsequent loop ticks.
pub fn (mut o OwnerLoop) schedule_disk_flush_retry(now_mono_ns i64) bool {
	if o.turn_ctrl.disk_flush_retry_pending {
		return false
	}
	if o.turn_ctrl.disk_flush_retry_attempts >= max_disk_flush_retries {
		o.turn_ctrl.disk_flush_retries_exhausted++
		eprintln('[scheduler] ERROR: disk flush retry budget exhausted (${max_disk_flush_retries}) exhausted_total=${o.turn_ctrl.disk_flush_retries_exhausted}')
		return false
	}
	if o.turn_ctrl.current_turn(0) == 0 {
		o.turn_ctrl.job_turns[0] = 1
	}
	sys_turn := o.turn_ctrl.current_turn(0)
	o.turn_ctrl.disk_flush_retry_attempts++
	o.turn_ctrl.disk_flush_retry_seq++
	rid := o.turn_ctrl.disk_flush_retry_seq
	attempt := o.turn_ctrl.disk_flush_retry_attempts
	fire_at := now_mono_ns + disk_flush_retry_backoff_ns * i64(attempt)
	o.turn_ctrl.disk_flush_retry_pending = true
	mut loop_ref := unsafe { &o }
	scheduled := o.turn_ctrl.schedule_retry(rid, 0, sys_turn, fire_at, fn [mut loop_ref, attempt] () {
		loop_ref.turn_ctrl.disk_flush_retry_pending = false
		if unsafe { loop_ref.sched == nil } || unsafe { loop_ref.sched.pending_disk_persists.len == 0 } {
			loop_ref.turn_ctrl.disk_flush_retry_attempts = 0
			return
		}
		if unsafe { loop_ref.sched.flush_pending_disk_persistence(0) } < 0 {
			eprintln('[scheduler] ERROR: scheduled disk flush retry attempt=${attempt} failed')
			if !loop_ref.schedule_disk_flush_retry(time.sys_mono_now()) {
				eprintln('[scheduler] ERROR: unable to re-schedule disk flush retry after attempt=${attempt}')
			}
			return
		}
		loop_ref.turn_ctrl.disk_flush_retry_attempts = 0
	})
	if !scheduled {
		o.turn_ctrl.disk_flush_retry_pending = false
		o.turn_ctrl.disk_flush_retry_attempts--
	}
	return scheduled
}

// suspend_turn executes flush-before-cancel for job_id (owner-loop thread only,
// or before start(); mutates o.pending/o.waiting/o.turn_ctrl directly).
pub fn (mut o OwnerLoop) suspend_turn(job_id int, flush_fn ?fn ()) bool {
	next_turn := if job_id > 0 {
		t := o.turn_ctrl.advance_turn(job_id)
		o.turn_ctrl.suspended_jobs[job_id] = true
		t
	} else {
		if o.turn_ctrl.current_turn(0) == 0 {
			o.turn_ctrl.job_turns[0] = 1
		}
		o.turn_ctrl.current_turn(0)
	}
	if fl := flush_fn {
		fl()
	}
	if unsafe { o.sched != nil } && unsafe { o.sched.pending_disk_persists.len > 0 } {
		if unsafe { o.sched.flush_pending_disk_persistence(0) } < 0 {
			eprintln('[scheduler] suspend_turn disk flush failed job=${job_id} turn=${next_turn}')
			if !o.schedule_disk_flush_retry(time.sys_mono_now()) {
				eprintln('[scheduler] suspend_turn disk flush retry skipped or exhausted job=${job_id}')
			}
		} else {
			o.turn_ctrl.disk_flush_retry_attempts = 0
		}
	}
	o.turn_ctrl.flushed_count++
	c_sp := o.turn_ctrl.cleanup_pending_spawns(job_id)
	d_rt := o.turn_ctrl.drop_stale_retries_for_job(job_id)
	if c_sp > 0 || d_rt > 0 {
		eprintln('[scheduler] suspend_turn job=${job_id} turn=${next_turn} spawns=${c_sp} retries=${d_rt}')
	}
	mut cancelled := false
	if job_id in o.pending {
		o.cancelled_wait[job_id] = true
		o.pending.delete(job_id)
		o.waiting = infra.prune_cancelled_waiting(o.waiting, o.cancelled_wait)
		o.cancelled_wait.delete(job_id)
		cancelled = true
	} else if unsafe { o.sched != nil } && unsafe { o.sched.cancel_request(job_id) } {
		if job_id in o.waiting {
			o.cancelled_wait[job_id] = true
			o.waiting = infra.prune_cancelled_waiting(o.waiting, o.cancelled_wait)
			o.cancelled_wait.delete(job_id)
		}
		cancelled = true
	}
	if cancelled || job_id in o.outs {
		o.retire_job_channel(job_id)
	}
	return cancelled
}

pub struct OwnerBudgetConfig {
pub:
	step_budget_us  i64 = 50_000
	tail_reserve_us i64 = 5_000
	max_tail_steps  int = 4
	config_ttl_ns   i64 = 10_000_000
}

pub struct OwnerBudgetState {
pub mut:
	cfg              OwnerBudgetConfig
	budget_us        i64
	spare_us         i64
	blocked_ticks    u64
	blocked_total_us i64
	tail_steps_run   u64
	last_step_us     i64
	cfg_cached       config.RuntimeConfig
	has_cfg_cached   bool
	cfg_cached_at_ns i64
}

fn new_owner_budget_state(cfg OwnerBudgetConfig) OwnerBudgetState {
	return OwnerBudgetState{
		cfg:       cfg
		budget_us: cfg.step_budget_us
		spare_us:  cfg.step_budget_us
	}
}

fn (mut b OwnerBudgetState) begin_iteration() {
	b.budget_us = b.cfg.step_budget_us
	b.spare_us = b.cfg.step_budget_us
}

fn (mut b OwnerBudgetState) consume_us(elapsed_us i64) {
	eff := if elapsed_us > 0 { elapsed_us } else { i64(0) }
	b.last_step_us = eff
	if b.spare_us > eff {
		b.spare_us -= eff
	} else {
		b.spare_us = 0
	}
}

fn (mut b OwnerBudgetState) record_blocked(wait_us i64) {
	b.blocked_ticks++
	if wait_us > 0 {
		b.blocked_total_us += wait_us
	}
}

fn (b &OwnerBudgetState) can_run_tail_step(tail_done int) bool {
	return tail_done < b.cfg.max_tail_steps && b.spare_us >= b.cfg.tail_reserve_us
}

fn (mut b OwnerBudgetState) invalidate_cfg_cache() {
	b.has_cfg_cached = false
}

fn (mut b OwnerBudgetState) snapshot_cfg_cached(mut cs config.ConfigStore, now_mono_ns i64, force bool) config.RuntimeConfig {
	if !force && b.has_cfg_cached && (b.cfg.config_ttl_ns <= 0
		|| (now_mono_ns - b.cfg_cached_at_ns) < b.cfg.config_ttl_ns) {
		return b.cfg_cached
	}
	snap := cs.snapshot()
	b.cfg_cached = snap
	b.has_cfg_cached = true
	b.cfg_cached_at_ns = now_mono_ns
	return snap
}

fn idle_coalesce_window_ns(last_lead_ns i64) i64 {
	if last_lead_ns > 0 && last_lead_ns < idle_burst_coalesce_ns {
		return last_lead_ns
	}
	return idle_burst_coalesce_ns
}

// adaptive_backoff_sleep_ns returns 0 for the first 8 spins (yield), then backs
// off exponentially from 100 us to 1 ms to avoid <100 us timer-slack sleeps.
fn adaptive_backoff_sleep_ns(spins int) i64 {
	if spins < 8 {
		return 0
	}
	shift := spins - 8
	if shift >= 4 {
		return 1_000_000
	}
	ns := i64(100_000) << shift
	return if ns > 1_000_000 { i64(1_000_000) } else { ns }
}

fn adaptive_backoff_wait(spins int) int {
	wait_ns := adaptive_backoff_sleep_ns(spins)
	if wait_ns == 0 {
		sys.sched_yield()
	} else {
		time.sleep(time.Duration(wait_ns))
	}
	return if spins < 12 { spins + 1 } else { 12 }
}
