module storage

import os
import sys

pub const rename_exchange_flag = sys.rename_exchange
pub const gen_pins_dir_name = '.gen_pins'
pub const default_seg_fd_pool_cap = 64
const scrub_cursor_file = '.scrub_cursor.ckpt'
const scrub_cursor_magic = 'ESSCRB01'
const scrub_cursor_version = u32(1)
const scrub_cursor_flag_completed = u32(1 << 0)
const scrub_cursor_fixed_bytes = 92
const scrub_cursor_max_name_len = 255
const default_scrub_chunk_size = 16
pub const default_wal_valve_min_growth_bytes = u64(64 * 1024)
pub const wal_valve_pause_mult = u64(2)
pub const wal_valve_truncate_mult = u64(4)
pub const wal_valve_abort_code = 'WAL_VALVE_ABORT'

pub enum WalValveState {
	normal
	pause_writers
	force_truncate
	abort_fail_closed
}

// WalCompactionValve triggers WAL compaction relative to the retained live
// baseline byte size using overflow-safe saturating arithmetic, enforcing a
// hard 2x writer pause, 4x TRUNCATE escalation, and fail-closed WAL_VALVE_ABORT.
pub struct WalCompactionValve {
pub mut:
	baseline_bytes   u64
	min_growth_bytes u64 = default_wal_valve_min_growth_bytes
	growth_ratio_num u64 = 2
	growth_ratio_den u64 = 1
	writers_paused   bool
	aborted          bool
	abort_reason     string
}

pub fn new_wal_compaction_valve(min_growth_bytes u64, growth_ratio_num u64, growth_ratio_den u64) WalCompactionValve {
	eff_min := if min_growth_bytes > 0 {
		min_growth_bytes
	} else {
		default_wal_valve_min_growth_bytes
	}
	eff_den := if growth_ratio_den > 0 { growth_ratio_den } else { u64(1) }
	eff_num := if growth_ratio_num > eff_den { growth_ratio_num } else { eff_den + 1 }
	return WalCompactionValve{
		baseline_bytes:   0
		min_growth_bytes: eff_min
		growth_ratio_num: eff_num
		growth_ratio_den: eff_den
	}
}

fn sat_add_u64(a u64, b u64) u64 {
	if a > ~u64(0) - b {
		return ~u64(0)
	}
	return a + b
}

fn sat_mul_u64(a u64, b u64) u64 {
	if a == 0 || b == 0 {
		return 0
	}
	if a > ~u64(0) / b {
		return ~u64(0)
	}
	return a * b
}

pub fn (v &WalCompactionValve) threshold_bytes() u64 {
	den := if v.growth_ratio_den > 0 { v.growth_ratio_den } else { u64(1) }
	num := if v.growth_ratio_num > den { v.growth_ratio_num } else { den + 1 }
	extra_num := num - den
	// Compute ceil(baseline * extra_num / den) without u64 overflow.
	mut ratio_growth := u64(0)
	if v.baseline_bytes > 0 && extra_num > 0 {
		if v.baseline_bytes > ~u64(0) / extra_num {
			ratio_growth = ~u64(0)
		} else {
			prod := v.baseline_bytes * extra_num
			ratio_growth = prod / den + if prod % den != 0 { u64(1) } else { u64(0) }
		}
	}
	min_g := if v.min_growth_bytes > 0 {
		v.min_growth_bytes
	} else {
		default_wal_valve_min_growth_bytes
	}
	growth := if ratio_growth > min_g { ratio_growth } else { min_g }
	return sat_add_u64(v.baseline_bytes, growth)
}

pub fn (v &WalCompactionValve) pause_threshold_bytes() u64 {
	return v.threshold_bytes()
}

pub fn (v &WalCompactionValve) truncate_threshold_bytes() u64 {
	base_t := v.threshold_bytes()
	ratio := wal_valve_truncate_mult / wal_valve_pause_mult
	return sat_mul_u64(base_t, ratio)
}

pub fn (v &WalCompactionValve) evaluate(current_wal_bytes u64) WalValveState {
	if v.aborted {
		return .abort_fail_closed
	}
	if current_wal_bytes >= v.truncate_threshold_bytes() {
		return .force_truncate
	}
	if v.should_compact(current_wal_bytes) {
		return .pause_writers
	}
	return .normal
}

pub fn (mut v WalCompactionValve) gate_writer(current_wal_bytes u64) !WalValveState {
	state := v.evaluate(current_wal_bytes)
	match state {
		.abort_fail_closed {
			v.writers_paused = true
			return error('${wal_valve_abort_code}: ${v.abort_reason}')
		}
		.force_truncate {
			v.writers_paused = true
			return .force_truncate
		}
		.pause_writers {
			v.writers_paused = true
			return .pause_writers
		}
		.normal {
			v.writers_paused = false
			return .normal
		}
	}
}

pub fn (mut v WalCompactionValve) record_truncate_result(ok bool, retained_live_bytes u64, post_wal_bytes u64) ! {
	trunc_limit := v.truncate_threshold_bytes()
	if !ok {
		v.aborted = true
		v.writers_paused = true
		v.abort_reason = 'WAL TRUNCATE failed (post_wal_bytes=${post_wal_bytes}, limit=${trunc_limit})'
		return error('${wal_valve_abort_code}: ${v.abort_reason}')
	}
	if post_wal_bytes >= trunc_limit {
		v.aborted = true
		v.writers_paused = true
		v.abort_reason = 'WAL remained at ${post_wal_bytes} B >= truncate limit ${trunc_limit} B after TRUNCATE'
		return error('${wal_valve_abort_code}: ${v.abort_reason}')
	}
	v.baseline_bytes = retained_live_bytes
	v.writers_paused = false
	v.aborted = false
	v.abort_reason = ''
}

pub fn (v &WalCompactionValve) should_compact(current_wal_bytes u64) bool {
	return current_wal_bytes >= v.pause_threshold_bytes()
}

pub fn (mut v WalCompactionValve) record_compacted(retained_live_bytes u64) {
	v.baseline_bytes = retained_live_bytes
	if !v.aborted {
		v.writers_paused = false
	}
}

// FdPoolEntry binds a cached open segment FD to its (st_dev, st_ino) identity
// so replaced or unlinked segment files are detected fail-closed on reuse.
pub struct FdPoolEntry {
pub:
	seg_id int
	fd     int
	dev    u64
	ino    u64
pub mut:
	last_used u64
}

pub struct BoundedSegFdPool {
pub mut:
	max_fds int = default_seg_fd_pool_cap
	tick    u64
	entries map[int]FdPoolEntry
	evicts  u64
	stale   u64
}

pub fn new_bounded_seg_fd_pool(max_fds int) BoundedSegFdPool {
	cap_fds := if max_fds > 0 { max_fds } else { default_seg_fd_pool_cap }
	return BoundedSegFdPool{
		max_fds: cap_fds
		entries: map[int]FdPoolEntry{}
	}
}

fn stat_fd_identity(fd int) !(u64, u64) {
	rc, st := sys.fstat(fd)
	if rc != 0 {
		return error('fstat failed on fd=${fd} (errno=${sys.last_errno()})')
	}
	if !st.is_reg() {
		return error('fd=${fd} is not a regular file')
	}
	return st.dev, st.ino
}

fn stat_path_identity(path string) !(u64, u64) {
	rc, st := sys.stat(path)
	if rc != 0 {
		return error('stat failed on ${path} (errno=${sys.last_errno()})')
	}
	if !st.is_reg() {
		return error('path ${path} is not a regular file')
	}
	return st.dev, st.ino
}

// get_validated returns a cached FD only if both fstat(fd) and stat(path) match
// the stored (st_dev, st_ino). Stale/replaced entries are closed and evicted.
pub fn (mut p BoundedSegFdPool) get_validated(seg_id int, path string) ?int {
	entry := p.entries[seg_id] or { return none }
	p_dev, p_ino := stat_path_identity(path) or {
		p.drop_entry(seg_id, true)
		return none
	}
	f_dev, f_ino := stat_fd_identity(entry.fd) or {
		p.drop_entry(seg_id, true)
		return none
	}
	if p_dev != entry.dev || p_ino != entry.ino || f_dev != entry.dev || f_ino != entry.ino {
		eprintln('[disk_tier] WARN: segment ${seg_id} (${path}) replaced on disk (dev/ino mismatch); closing stale fd')
		p.drop_entry(seg_id, true)
		return none
	}
	p.tick++
	p.entries[seg_id] = FdPoolEntry{
		seg_id:    entry.seg_id
		fd:        entry.fd
		dev:       entry.dev
		ino:       entry.ino
		last_used: p.tick
	}
	return entry.fd
}

fn (mut p BoundedSegFdPool) drop_entry(seg_id int, is_stale bool) {
	if entry := p.entries[seg_id] {
		if entry.fd >= 0 && sys.close(entry.fd) != 0 {
			eprintln('[disk_tier] WARN: close failed on pooled seg ${seg_id} fd=${entry.fd} (errno=${sys.last_errno()})')
		}
		p.entries.delete(seg_id)
		if is_stale {
			p.stale++
		} else {
			p.evicts++
		}
	}
}

// evict_lru_one closes and removes the least-recently-used idle segment FD.
// Returns the evicted seg_id, or -1 if no idle entry could be evicted.
pub fn (mut p BoundedSegFdPool) evict_lru_one(in_flight map[int]int) int {
	mut victim := -1
	mut oldest := u64(0xffffffffffffffff)
	for sid, entry in p.entries {
		if (in_flight[sid] or { 0 }) > 0 {
			continue
		}
		if victim == -1 || entry.last_used < oldest {
			victim = sid
			oldest = entry.last_used
		}
	}
	if victim != -1 {
		p.drop_entry(victim, false)
	}
	return victim
}

// insert records a newly opened segment FD bound to (dev, ino), evicting idle
// LRU entries as needed to stay within `max_fds`. Returns evicted seg_ids.
pub fn (mut p BoundedSegFdPool) insert(seg_id int, fd int, dev u64, ino u64, in_flight map[int]int) []int {
	mut evicted := []int{}
	cap_fds := if p.max_fds > 0 { p.max_fds } else { default_seg_fd_pool_cap }
	if seg_id in p.entries {
		old := p.entries[seg_id]
		if old.fd != fd && old.fd >= 0 {
			p.drop_entry(seg_id, false)
			evicted << seg_id
		}
	}
	for p.entries.len >= cap_fds {
		vid := p.evict_lru_one(in_flight)
		if vid == -1 {
			break
		}
		evicted << vid
	}
	p.tick++
	p.entries[seg_id] = FdPoolEntry{
		seg_id:    seg_id
		fd:        fd
		dev:       dev
		ino:       ino
		last_used: p.tick
	}
	return evicted
}

pub fn (mut p BoundedSegFdPool) remove_without_close(seg_id int) {
	p.entries.delete(seg_id)
}

pub fn (mut p BoundedSegFdPool) clear_unlocked() {
	p.entries = map[int]FdPoolEntry{}
}

// SessionGenerationPin records a live cross-process reader pin inside
// `<dir>/.gen_pins/` bound to the reader's PID and Linux boot_id so
// gc_stale_generations preserves pinned generations while reaping dead pins.
pub struct SessionGenerationPin {
pub:
	dir      string
	gen_name string
	pin_path string
	pid      int
	boot_id  string
pub mut:
	released bool = true
}

fn is_safe_generation_name(gen_name string) bool {
	if !gen_name.starts_with('gen_') || gen_name.len <= 4 {
		return false
	}
	if gen_name.contains('..') || gen_name.contains('/') || gen_name.contains('\\')
		|| gen_name.contains('\x00') {
		return false
	}
	for b in gen_name.bytes() {
		ok := (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
			|| b == `_` || b == `-`
		if !ok {
			return false
		}
	}
	return true
}

fn read_linux_boot_id() string {
	path := '/proc/sys/kernel/random/boot_id'
	fd := sys.open(path, sys.o_rdonly | disk_open_safe_flags)
	if fd < 0 {
		eprintln('[disk_tier] WARN: unable to read ${path} (errno=${sys.last_errno()})')
		return ''
	}
	defer {
		if sys.close(fd) != 0 {
			eprintln('[disk_tier] WARN: close failed on ${path} (errno=${sys.last_errno()})')
		}
	}
	mut buf := []u8{len: 128}
	mut total := 0
	for total < buf.len {
		n := sys.read(fd, unsafe { voidptr(u64(buf.data) + u64(total)) }, u64(buf.len - total))
		if n < 0 {
			err_no := sys.last_errno()
			if err_no == sys.eintr {
				continue
			}
			eprintln('[disk_tier] WARN: read failed on ${path} (errno=${err_no})')
			return ''
		}
		if n == 0 {
			break
		}
		total += int(n)
	}
	if total == 0 {
		return ''
	}
	return buf[..total].bytestr().trim_space()
}

fn parse_positive_decimal_int(raw string) ?int {
	if raw.len == 0 || raw.len > 10 {
		return none
	}
	mut val := i64(0)
	for b in raw.bytes() {
		if b < `0` || b > `9` {
			return none
		}
		val = val * 10 + i64(b - `0`)
		if val > i64(0x7fffffff) {
			return none
		}
	}
	if val <= 0 {
		return none
	}
	return int(val)
}

fn is_pin_record_alive(pin_pid int, pin_boot_id string, cur_boot_id string) bool {
	if pin_pid <= 0 {
		return false
	}
	if pin_boot_id.len > 0 && cur_boot_id.len > 0 && pin_boot_id != cur_boot_id {
		return false
	}
	if sys.kill_pid(pin_pid, 0) == 0 {
		return true
	}
	err_no := sys.last_errno()
	if err_no == sys.esrch {
		return false
	}
	if err_no == sys.eperm {
		return true
	}
	eprintln('[disk_tier] WARN: kill(${pin_pid}, 0) returned errno=${err_no}; treating pin as alive')
	return true
}

fn open_or_create_gen_pins_dir(dir string, create bool) !int {
	pins_path := os.join_path(dir, gen_pins_dir_name)
	if create && !os.exists(pins_path) {
		os.mkdir(pins_path) or {
			if !os.is_dir(pins_path) {
				return error('gen_pins: mkdir failed for ${pins_path}: ${err}')
			}
		}
		if sys.chmod(pins_path, u32(0o700)) != 0 {
			eprintln('[disk_tier] WARN: chmod(0700) failed on ${pins_path} (errno=${sys.last_errno()})')
		}
	}
	dfd := sys.open(pins_path, sys.o_rdonly | sys.o_directory | sys.o_nofollow | sys.o_cloexec)
	if dfd < 0 {
		return error('gen_pins: open dir failed ${pins_path} (errno=${sys.last_errno()})')
	}
	return dfd
}

fn close_fd_warn(fd int, label string) {
	if fd >= 0 && sys.close(fd) != 0 {
		eprintln('[disk_tier] WARN: close failed on ${label} (errno=${sys.last_errno()})')
	}
}

fn unlinkat_warn(dfd int, leaf string, label string) bool {
	if sys.unlinkat(dfd, leaf, 0) != 0 {
		ul_err := sys.last_errno()
		if ul_err != sys.enoent {
			eprintln('[disk_tier] WARN: unlinkat failed on ${label} (errno=${ul_err})')
		}
		return false
	}
	return true
}

fn write_new_file_at_fsync(dfd int, leaf string, path string, data voidptr, length int, label string) ! {
	fd := sys.openat(dfd, leaf, sys.o_wronly | sys.o_creat | sys.o_excl | disk_open_safe_flags,
		u32(0o600))
	if fd < 0 {
		return error('${label}: openat failed for ${path} (errno=${sys.last_errno()})')
	}
	wn := pwrite_all(fd, data, length, 0)
	if wn != length {
		close_fd_warn(fd, path)
		unlinkat_warn(dfd, leaf, path)
		return error('${label}: short write ${wn}/${length} on ${path}')
	}
	fs_rc := sys.fsync(fd)
	fs_err := if fs_rc != 0 { sys.last_errno() } else { 0 }
	cl_rc := sys.close(fd)
	if fs_rc != 0 || cl_rc != 0 {
		sync_err := if fs_rc != 0 { fs_err } else { sys.last_errno() }
		unlinkat_warn(dfd, leaf, path)
		return error('${label}: fsync/close failed on ${path} (errno=${sync_err})')
	}
}

fn fsync_pins_dir_checked(pins_dfd int, dir string) ! {
	if sys.fsync(pins_dfd) != 0 {
		return error('SessionGenerationPin.release: fsync pins dir failed for ${dir} (errno=${sys.last_errno()})')
	}
}

pub fn acquire_session_generation_pin(dir string, gen_name string) !SessionGenerationPin {
	if dir.len == 0 || !os.is_dir(dir) {
		return error('acquire_session_generation_pin: dir must be an existing directory')
	}
	if !is_safe_generation_name(gen_name) {
		return error('acquire_session_generation_pin: invalid generation name "${gen_name}"')
	}
	lock_path := os.join_path(dir, '.gen_gc.lock')
	lfd := sys.open_mode(lock_path, sys.o_rdwr | sys.o_creat | disk_open_safe_flags, u32(0o600))
	if lfd < 0 {
		return error('acquire_session_generation_pin: failed to open lock ${lock_path} (errno=${sys.last_errno()})')
	}
	defer {
		if sys.flock(lfd, disk_lock_un) != 0 {
			eprintln('[disk_tier] WARN: flock unlock failed on ${lock_path} (errno=${sys.last_errno()})')
		}
		close_fd_warn(lfd, lock_path)
	}
	if sys.flock(lfd, disk_lock_ex) != 0 {
		return error('acquire_session_generation_pin: flock failed on ${lock_path} (errno=${sys.last_errno()})')
	}
	pins_dfd := open_or_create_gen_pins_dir(dir, true)!
	defer { close_fd_warn(pins_dfd, 'pins dirfd in ${dir}') }
	pid := os.getpid()
	boot_id := read_linux_boot_id()
	pin_file := '${gen_name}.${pid}.${random_hex_12()}.pin'
	pin_path := os.join_path(os.join_path(dir, gen_pins_dir_name), pin_file)
	payload := 'gen=${gen_name}\npid=${pid}\nboot_id=${boot_id}\n'
	write_new_file_at_fsync(pins_dfd, pin_file, pin_path, payload.str, payload.len,
		'acquire_session_generation_pin')!
	if sys.fsync(pins_dfd) != 0 {
		return error('acquire_session_generation_pin: fsync pins dir failed in ${dir} (errno=${sys.last_errno()})')
	}
	return SessionGenerationPin{
		dir:      dir
		gen_name: gen_name
		pin_path: pin_path
		pid:      pid
		boot_id:  boot_id
		released: false
	}
}

pub fn (mut p SessionGenerationPin) release() ! {
	if p.released || p.pin_path.len == 0 {
		p.released = true
		return
	}
	pins_dfd := open_or_create_gen_pins_dir(p.dir, false) or {
		if os.exists(p.pin_path) {
			return err
		}
		p.released = true
		return
	}
	defer { close_fd_warn(pins_dfd, 'pins dirfd during release') }
	leaf := os.file_name(p.pin_path)
	if leaf.len > 0 && leaf != '.' && leaf != '..' {
		if sys.unlinkat(pins_dfd, leaf, 0) != 0 {
			ul_err := sys.last_errno()
			if ul_err != sys.enoent {
				return error('SessionGenerationPin.release: unlinkat failed for ${p.pin_path} (errno=${ul_err})')
			}
		}
		fsync_pins_dir_checked(pins_dfd, p.dir)!
	}
	p.released = true
}

fn read_pin_file_at(pins_dfd int, name string) !(string, int, string) {
	fd := sys.openat(pins_dfd, name, sys.o_rdonly | disk_open_safe_flags, u32(0))
	if fd < 0 {
		return error('openat pin failed (errno=${sys.last_errno()})')
	}
	defer { close_fd_warn(fd, 'pin ${name}') }
	st_rc, st := sys.fstat(fd)
	if st_rc != 0 {
		return error('fstat pin failed (errno=${sys.last_errno()})')
	}
	if !st.is_reg() || st.size <= 0 || st.size > 4096 {
		return error('invalid pin file type or size (${st.size})')
	}
	mut buf := []u8{len: int(st.size)}
	nr := pread_all(fd, buf.data, buf.len, 0)
	if nr != buf.len {
		return error('short pin read (${nr}/${buf.len})')
	}
	mut gen_name := ''
	mut pid_val := 0
	mut boot_id := ''
	for line in buf.bytestr().split_into_lines() {
		t := line.trim_space()
		if t.starts_with('gen=') {
			gen_name = t[4..].trim_space()
		} else if t.starts_with('pid=') {
			pid_val = parse_positive_decimal_int(t[4..].trim_space()) or { 0 }
		} else if t.starts_with('boot_id=') {
			boot_id = t[8..].trim_space()
		}
	}
	if !is_safe_generation_name(gen_name) || pid_val <= 0 {
		return error('malformed pin record')
	}
	return gen_name, pid_val, boot_id
}

fn collect_live_pinned_generations_and_reap(dir string) !(map[string]bool, int) {
	mut pinned := map[string]bool{}
	pins_path := os.join_path(dir, gen_pins_dir_name)
	if !os.exists(pins_path) {
		return pinned, 0
	}
	pins_dfd := open_or_create_gen_pins_dir(dir, false)!
	defer { close_fd_warn(pins_dfd, 'pins dirfd in ${dir}') }
	entries := os.ls(pins_path) or {
		return error('collect_live_pinned_generations_and_reap: ls failed for ${pins_path}: ${err}')
	}
	cur_boot_id := read_linux_boot_id()
	mut reaped := 0
	for name in entries {
		if !name.ends_with('.pin') {
			continue
		}
		st_rc, st := sys.fstatat(pins_dfd, name, sys.at_symlink_nofollow)
		if st_rc != 0 {
			st_err := sys.last_errno()
			if st_err != sys.enoent {
				eprintln('[disk_tier] WARN: fstatat failed on pin ${name} (errno=${st_err})')
			}
			continue
		}
		if !st.is_reg() {
			eprintln('[disk_tier] WARN: ignoring non-regular entry in .gen_pins: ${name}')
			continue
		}
		gen_name, pin_pid, pin_boot_id := read_pin_file_at(pins_dfd, name) or {
			eprintln('[disk_tier] WARN: reaping malformed pin ${name} in ${pins_path}: ${err}')
			if unlinkat_warn(pins_dfd, name, 'malformed pin ${name}') {
				reaped++
			}
			continue
		}
		if !is_pin_record_alive(pin_pid, pin_boot_id, cur_boot_id) {
			if unlinkat_warn(pins_dfd, name, 'dead pin ${name}') {
				reaped++
			}
			continue
		}
		pinned[gen_name] = true
	}
	if reaped > 0 {
		if sys.fsync(pins_dfd) != 0 {
			return error('collect_live_pinned_generations_and_reap: fsync pins dir failed in ${dir} (errno=${sys.last_errno()})')
		}
	}
	return pinned, reaped
}

fn is_valid_swap_leaf(leaf string) bool {
	return leaf.len > 0 && leaf != '.' && leaf != '..' && !leaf.contains('/')
		&& !leaf.contains('\\') && !leaf.contains('\x00')
}

// atomic_exchange_files swaps two existing regular non-symlink files atomically
// via renameat2(RENAME_EXCHANGE). Fails closed loudly on ENOSYS/EINVAL/EOPNOTSUPP
// or non-regular targets rather than performing a non-atomic multi-step rename.
pub fn atomic_exchange_files(path_a string, path_b string) ! {
	if path_a.len == 0 || path_b.len == 0 || path_a.contains('\x00') || path_b.contains('\x00') {
		return error('atomic_exchange_files: paths must be non-empty and NUL-free')
	}
	dir_a := if os.dir(path_a).len > 0 { os.dir(path_a) } else { '.' }
	dir_b := if os.dir(path_b).len > 0 { os.dir(path_b) } else { '.' }
	name_a := os.file_name(path_a)
	name_b := os.file_name(path_b)
	if !is_valid_swap_leaf(name_a) || !is_valid_swap_leaf(name_b) {
		return error('atomic_exchange_files: invalid filename component')
	}
	if os.real_path(dir_a) == os.real_path(dir_b) && name_a == name_b {
		return error('atomic_exchange_files: refusing self-exchange on ${path_a}')
	}
	dir_flags := sys.o_rdonly | sys.o_directory | sys.o_nofollow | sys.o_cloexec
	dfd_a := sys.open(dir_a, dir_flags)
	if dfd_a < 0 {
		return error('atomic_exchange_files: open dir failed ${dir_a} (errno=${sys.last_errno()})')
	}
	defer { close_fd_warn(dfd_a, 'exchange dirfd ${dir_a}') }
	same_dir := os.real_path(dir_a) == os.real_path(dir_b)
	mut dfd_b := dfd_a
	if !same_dir {
		dfd_b = sys.open(dir_b, dir_flags)
		if dfd_b < 0 {
			return error('atomic_exchange_files: open dir failed ${dir_b} (errno=${sys.last_errno()})')
		}
	}
	defer {
		if !same_dir {
			close_fd_warn(dfd_b, 'exchange dirfd ${dir_b}')
		}
	}
	for entry_pair in [[dfd_a, 0], [dfd_b, 1]] {
		cur_dfd := entry_pair[0]
		cur_name := if entry_pair[1] == 0 { name_a } else { name_b }
		cur_path := if entry_pair[1] == 0 { path_a } else { path_b }
		pfd := sys.openat(cur_dfd, cur_name, sys.o_rdonly | disk_open_safe_flags, u32(0))
		if pfd < 0 {
			return error('atomic_exchange_files: probe failed for ${cur_path} (errno=${sys.last_errno()})')
		}
		fst_rc, st := sys.fstat(pfd)
		fst_err := sys.last_errno()
		close_fd_warn(pfd, 'probe fd for ${cur_path}')
		if fst_rc != 0 {
			return error('atomic_exchange_files: fstat failed for ${cur_path} (errno=${fst_err})')
		}
		if !st.is_reg() {
			return error('atomic_exchange_files: target is not a regular file: ${cur_path}')
		}
	}
	if sys.renameat2(dfd_a, name_a, dfd_b, name_b, rename_exchange_flag) != 0 {
		err_no := sys.last_errno()
		if err_no == sys.enosys || err_no == sys.einval || err_no == sys.eopnotsupp {
			return error('atomic_exchange_files: renameat2(RENAME_EXCHANGE) unsupported (errno=${err_no}); refusing non-atomic fallback for ${path_a} <-> ${path_b}')
		}
		return error('atomic_exchange_files: renameat2(RENAME_EXCHANGE) failed for ${path_a} <-> ${path_b} (errno=${err_no})')
	}
	if sys.fsync(dfd_a) != 0 {
		return error('atomic_exchange_files: fsync dir failed ${dir_a} (errno=${sys.last_errno()})')
	}
	if !same_dir && sys.fsync(dfd_b) != 0 {
		return error('atomic_exchange_files: fsync dir failed ${dir_b} (errno=${sys.last_errno()})')
	}
}

// atomic_install_or_exchange_file installs tmp_path at dst_path atomically:
// uses RENAME_NOREPLACE when dst_path is absent and RENAME_EXCHANGE when it
// already exists, removing the displaced previous regular file only after swap.
fn atomic_install_or_exchange_file(tmp_path string, dst_path string, label string) ! {
	parent := if os.dir(dst_path).len > 0 { os.dir(dst_path) } else { '.' }
	tmp_parent := if os.dir(tmp_path).len > 0 { os.dir(tmp_path) } else { '.' }
	if os.real_path(parent) != os.real_path(tmp_parent) {
		return error('atomic_install_or_exchange_file(${label}): tmp and dst must share parent directory')
	}
	tmp_name := os.file_name(tmp_path)
	dst_name := os.file_name(dst_path)
	if !is_valid_swap_leaf(tmp_name) || !is_valid_swap_leaf(dst_name) {
		return error('atomic_install_or_exchange_file(${label}): invalid filename component')
	}
	dfd := sys.open(parent, sys.o_rdonly | sys.o_directory | sys.o_nofollow | sys.o_cloexec)
	if dfd < 0 {
		return error('atomic_install_or_exchange_file(${label}): open dir failed ${parent} (errno=${sys.last_errno()})')
	}
	defer { close_fd_warn(dfd, 'install dirfd ${parent}') }
	rc := sys.renameat2(dfd, tmp_name, dfd, dst_name, sys.rename_noreplace)
	if rc == 0 {
		if sys.fsync(dfd) != 0 {
			return error('atomic_install_or_exchange_file(${label}): fsync dir failed ${parent} (errno=${sys.last_errno()})')
		}
		return
	}
	err_no := sys.last_errno()
	if err_no == sys.eexist {
		atomic_exchange_files(tmp_path, dst_path)!
		remove_tmp_checked(tmp_path, label)
		if sys.fsync(dfd) != 0 {
			return error('atomic_install_or_exchange_file(${label}): fsync dir failed after exchange ${parent} (errno=${sys.last_errno()})')
		}
		return
	}
	if err_no == sys.enosys || err_no == sys.einval || err_no == sys.eopnotsupp {
		return error('atomic_install_or_exchange_file(${label}): renameat2(RENAME_NOREPLACE) unsupported (errno=${err_no}); refusing non-atomic fallback')
	}
	return error('atomic_install_or_exchange_file(${label}): renameat2 failed ${tmp_path} -> ${dst_path} (errno=${err_no})')
}

struct ScrubCursor {
	completed      bool
	chunk_size     u32
	next_chunk     u64
	total_chunks   u64
	scope_hash     u64
	items_scrubbed u64
	last_name      string
}

struct ScrubCursorLoadResult {
	cursor        ScrubCursor
	resumed       bool
	corrupt_reset bool
	reason        string
}

struct ScrubPassResult {
	removed         int
	chunks_done     int
	next_chunk      u64
	resumed         bool
	corrupt_reset   bool
	completed       bool
	inspected_names []string
}

fn scrub_scope_hash(active_gen string, dir_dev u64, dir_ino u64) u64 {
	mut data := []u8{cap: 19 + 20 + active_gen.len}
	data << 'esv-scrub-scope-v1\x00'.bytes()
	append_u64_le(mut data, dir_dev)
	append_u64_le(mut data, dir_ino)
	append_u32_le(mut data, u32(active_gen.len))
	data << active_gen.bytes()
	digest := sha256_bytes32(data)
	mut out := u64(0)
	for i := 0; i < 8; i++ {
		out |= u64(digest[i]) << u64(i * 8)
	}
	return out
}

fn checked_add_u64(a u64, b u64, label string) !u64 {
	if a > ~u64(0) - b {
		return error('${label}: u64 overflow (${a} + ${b})')
	}
	return a + b
}

fn validate_scrub_cursor_fields(cursor ScrubCursor, label string) ! {
	if cursor.chunk_size == 0 {
		return error('${label}: chunk_size must be > 0')
	}
	if cursor.last_name.len > scrub_cursor_max_name_len {
		return error('${label}: last_name length ${cursor.last_name.len} exceeds ${scrub_cursor_max_name_len}')
	}
	if cursor.last_name.len > 0 && !is_valid_swap_leaf(cursor.last_name) {
		return error('${label}: invalid last_name leaf component')
	}
	if cursor.completed {
		if cursor.next_chunk != 0 || cursor.total_chunks != 0 || cursor.last_name.len != 0 {
			return error('${label}: non-canonical completed cursor')
		}
	} else {
		if cursor.next_chunk > 0 && cursor.total_chunks == 0 {
			return error('${label}: non-zero next_chunk requires total_chunks > 0')
		}
		if cursor.next_chunk > cursor.total_chunks {
			return error('${label}: next_chunk ${cursor.next_chunk} > total_chunks ${cursor.total_chunks}')
		}
		if cursor.next_chunk > 0 && cursor.last_name.len == 0 {
			return error('${label}: non-zero next_chunk requires last_name')
		}
	}
}

fn scrub_cursor_reset(dir string, reason string) ScrubCursorLoadResult {
	eprintln('[disk_tier] WARN: scrub cursor failed closed in ${dir}: ${reason}; resetting to chunk 0')
	return ScrubCursorLoadResult{
		corrupt_reset: true
		reason:        reason
	}
}

fn encode_scrub_cursor(cursor ScrubCursor) ![]u8 {
	validate_scrub_cursor_fields(cursor, 'encode_scrub_cursor')!
	flags := if cursor.completed { scrub_cursor_flag_completed } else { u32(0) }
	mut buf := []u8{cap: scrub_cursor_fixed_bytes + cursor.last_name.len}
	buf << scrub_cursor_magic.bytes()
	append_u32_le(mut buf, scrub_cursor_version)
	append_u32_le(mut buf, flags)
	append_u32_le(mut buf, cursor.chunk_size)
	append_u32_le(mut buf, u32(cursor.last_name.len))
	append_u64_le(mut buf, cursor.next_chunk)
	append_u64_le(mut buf, cursor.total_chunks)
	append_u64_le(mut buf, cursor.scope_hash)
	append_u64_le(mut buf, cursor.items_scrubbed)
	if cursor.last_name.len > 0 {
		buf << cursor.last_name.bytes()
	}
	append_u32_le(mut buf, crc32c(buf))
	sha := sha256_bytes32(buf)
	buf << sha[..]
	return buf
}

fn decode_scrub_cursor(raw []u8) !ScrubCursor {
	if raw.len < scrub_cursor_fixed_bytes
		|| raw.len > scrub_cursor_fixed_bytes + scrub_cursor_max_name_len {
		return error('decode_scrub_cursor: invalid length ${raw.len}')
	}
	if raw[0..8].bytestr() != scrub_cursor_magic {
		return error('decode_scrub_cursor: invalid magic')
	}
	ver := read_u32_le(raw, 8)
	if ver != scrub_cursor_version {
		return error('decode_scrub_cursor: unsupported version ${ver}')
	}
	flags := read_u32_le(raw, 12)
	if (flags & ~scrub_cursor_flag_completed) != 0 {
		return error('decode_scrub_cursor: unknown flags 0x${flags:08x}')
	}
	name_len_u := read_u32_le(raw, 20)
	if name_len_u > u32(scrub_cursor_max_name_len) {
		return error('decode_scrub_cursor: name_len ${name_len_u} exceeds ${scrub_cursor_max_name_len}')
	}
	name_len := int(name_len_u)
	if raw.len != scrub_cursor_fixed_bytes + name_len {
		return error('decode_scrub_cursor: length mismatch (${raw.len} != ${scrub_cursor_fixed_bytes + name_len})')
	}
	crc_off := 56 + name_len
	sha_off := crc_off + 4
	if crc32c(raw[..crc_off]) != read_u32_le(raw, crc_off) {
		return error('decode_scrub_cursor: CRC32C mismatch')
	}
	mut stored_sha := [32]u8{}
	for i := 0; i < 32; i++ {
		stored_sha[i] = raw[sha_off + i]
	}
	if !sha256_equal(sha256_bytes32(raw[..sha_off]), stored_sha) {
		return error('decode_scrub_cursor: SHA-256 mismatch')
	}
	cursor := ScrubCursor{
		completed:      (flags & scrub_cursor_flag_completed) != 0
		chunk_size:     read_u32_le(raw, 16)
		next_chunk:     read_u64_le(raw, 24)
		total_chunks:   read_u64_le(raw, 32)
		scope_hash:     read_u64_le(raw, 40)
		items_scrubbed: read_u64_le(raw, 48)
		last_name:      if name_len > 0 { raw[56..56 + name_len].bytestr() } else { '' }
	}
	validate_scrub_cursor_fields(cursor, 'decode_scrub_cursor')!
	return cursor
}

fn save_scrub_cursor_atomic(dir string, cursor ScrubCursor) ! {
	if dir.len == 0 || dir.contains('\x00') || !os.is_dir(dir) {
		return error('save_scrub_cursor_atomic: invalid directory "${dir}"')
	}
	payload := encode_scrub_cursor(cursor)!
	dfd := sys.open(dir, sys.o_rdonly | sys.o_directory | sys.o_nofollow | sys.o_cloexec)
	if dfd < 0 {
		return error('save_scrub_cursor_atomic: open dir failed ${dir} (errno=${sys.last_errno()})')
	}
	defer { close_fd_warn(dfd, 'scrub cursor dirfd ${dir}') }
	tmp_leaf := '.scrub_cursor.${os.getpid()}.${random_hex_12()}.tmp'
	tmp_path := os.join_path(dir, tmp_leaf)
	ckpt_path := os.join_path(dir, scrub_cursor_file)
	write_new_file_at_fsync(dfd, tmp_leaf, tmp_path, payload.data, payload.len,
		'save_scrub_cursor_atomic')!
	atomic_install_or_exchange_file(tmp_path, ckpt_path, 'scrub_cursor') or {
		unlinkat_warn(dfd, tmp_leaf, tmp_path)
		return err
	}
}

fn load_scrub_cursor_or_reset(dir string, expected_scope_hash u64) ScrubCursorLoadResult {
	dfd := sys.open(dir, sys.o_rdonly | sys.o_directory | sys.o_nofollow | sys.o_cloexec)
	if dfd < 0 {
		return scrub_cursor_reset(dir, 'open dir failed (errno=${sys.last_errno()})')
	}
	defer { close_fd_warn(dfd, 'scrub cursor dirfd ${dir}') }
	fd := sys.openat(dfd, scrub_cursor_file, sys.o_rdonly | disk_open_safe_flags, u32(0))
	if fd < 0 {
		err_no := sys.last_errno()
		if err_no == sys.enoent {
			return ScrubCursorLoadResult{}
		}
		return scrub_cursor_reset(dir, 'openat cursor failed (errno=${err_no})')
	}
	defer { close_fd_warn(fd, 'scrub cursor fd in ${dir}') }
	st_rc, st := sys.fstat(fd)
	if st_rc != 0 {
		return scrub_cursor_reset(dir, 'fstat cursor failed (errno=${sys.last_errno()})')
	}
	max_bytes := i64(scrub_cursor_fixed_bytes + scrub_cursor_max_name_len)
	if !st.is_reg() || st.size < i64(scrub_cursor_fixed_bytes) || st.size > max_bytes {
		return scrub_cursor_reset(dir, 'invalid cursor file type or size (${st.size})')
	}
	mut buf := []u8{len: int(st.size)}
	nr := pread_all(fd, buf.data, buf.len, 0)
	if nr != buf.len {
		return scrub_cursor_reset(dir, 'short cursor read (${nr}/${buf.len})')
	}
	cursor := decode_scrub_cursor(buf) or { return scrub_cursor_reset(dir, err.msg()) }
	if cursor.completed {
		return ScrubCursorLoadResult{
			cursor: cursor
		}
	}
	if cursor.scope_hash != expected_scope_hash {
		return scrub_cursor_reset(dir, 'scope_hash mismatch')
	}
	return ScrubCursorLoadResult{
		cursor:  cursor
		resumed: cursor.last_name.len > 0
	}
}

fn gc_stale_generations_with_chunk_limit(dir string, active_gen string, chunk_size int, max_chunks int) !ScrubPassResult {
	if dir.len == 0 || !os.is_dir(dir) {
		return ScrubPassResult{
			completed: true
		}
	}
	eff_chunk := if chunk_size > 0 { chunk_size } else { default_scrub_chunk_size }
	lock_path := os.join_path(dir, '.gen_gc.lock')
	lfd := sys.open_mode(lock_path, sys.o_rdwr | sys.o_creat | disk_open_safe_flags, u32(0o600))
	if lfd < 0 {
		return error('gc_stale_generations: failed to open lock ${lock_path} (errno=${sys.last_errno()})')
	}
	defer {
		if sys.flock(lfd, disk_lock_un) != 0 {
			eprintln('[disk_tier] WARN: flock unlock failed on ${lock_path} (errno=${sys.last_errno()})')
		}
		close_fd_warn(lfd, lock_path)
	}
	if sys.flock(lfd, disk_lock_ex | disk_lock_nb) != 0 {
		flock_err := sys.last_errno()
		if flock_err == sys.ewouldblock || flock_err == sys.eagain {
			return ScrubPassResult{}
		}
		return error('gc_stale_generations: flock failed on ${lock_path} (errno=${flock_err})')
	}
	pinned_gens, _ := collect_live_pinned_generations_and_reap(dir)!
	dfd := sys.open(dir, sys.o_rdonly | sys.o_directory | sys.o_nofollow | sys.o_cloexec)
	if dfd < 0 {
		return error('gc_stale_generations: open dir failed ${dir} (errno=${sys.last_errno()})')
	}
	defer { close_fd_warn(dfd, 'gc dirfd ${dir}') }
	dir_st_rc, dir_st := sys.fstat(dfd)
	if dir_st_rc != 0 {
		return error('gc_stale_generations: fstat dir failed ${dir} (errno=${sys.last_errno()})')
	}
	scope_hash := scrub_scope_hash(active_gen, dir_st.dev, dir_st.ino)
	load := load_scrub_cursor_or_reset(dir, scope_hash)
	resume_after := if load.resumed { load.cursor.last_name } else { '' }
	prev_chunk := if load.resumed { load.cursor.next_chunk } else { u64(0) }
	prev_items := if load.resumed { load.cursor.items_scrubbed } else { u64(0) }
	entries := os.ls(dir) or {
		return error('gc_stale_generations: ls failed for ${dir}: ${err}')
	}
	mut pending := []string{}
	for name in entries {
		if !name.starts_with('gen_') {
			continue
		}
		if resume_after.len > 0 && name <= resume_after {
			continue
		}
		pending << name
	}
	pending.sort()
	if pending.len == 0 {
		if load.resumed || load.corrupt_reset {
			save_scrub_cursor_atomic(dir, ScrubCursor{
				completed:      true
				chunk_size:     u32(eff_chunk)
				scope_hash:     scope_hash
				items_scrubbed: prev_items
			})!
		}
		return ScrubPassResult{
			resumed:       load.resumed
			corrupt_reset: load.corrupt_reset
			completed:     true
		}
	}
	rem_chunks := u64(((pending.len - 1) / eff_chunk) + 1)
	total_chunks := checked_add_u64(prev_chunk, rem_chunks, 'gc_stale_generations total_chunks')!
	mut removed := 0
	mut chunks_done := 0
	mut cur_next_chunk := prev_chunk
	mut completed := false
	mut inspected := []string{cap: pending.len}
	for chunk_off := 0; chunk_off < pending.len; chunk_off += eff_chunk {
		if max_chunks > 0 && chunks_done >= max_chunks {
			break
		}
		rem := pending.len - chunk_off
		chunk_len := if eff_chunk < rem { eff_chunk } else { rem }
		chunk_end := chunk_off + chunk_len
		mut chunk_removed := 0
		mut last_in_chunk := resume_after
		for name in pending[chunk_off..chunk_end] {
			inspected << name
			last_in_chunk = name
			if active_gen.len > 0 && (name == active_gen || name.starts_with(active_gen + '.')) {
				continue
			}
			mut is_pinned := false
			for pgen, _ in pinned_gens {
				if name == pgen || name.starts_with(pgen + '.') {
					is_pinned = true
					break
				}
			}
			if is_pinned {
				continue
			}
			st_rc, st := sys.fstatat(dfd, name, sys.at_symlink_nofollow)
			if st_rc != 0 {
				st_err := sys.last_errno()
				if st_err != sys.enoent {
					eprintln('[disk_tier] WARN: fstatat failed on ${name} in ${dir} (errno=${st_err})')
				}
				continue
			}
			if !st.is_reg() {
				continue
			}
			if sys.unlinkat(dfd, name, 0) != 0 {
				ul_err := sys.last_errno()
				if ul_err != sys.enoent {
					eprintln('[disk_tier] WARN: unlinkat failed on stale gen ${name} in ${dir} (errno=${ul_err})')
				}
				continue
			}
			chunk_removed++
			removed++
		}
		if chunk_removed > 0 {
			if sys.fsync(dfd) != 0 {
				return error('gc_stale_generations: fsync dir failed ${dir} (errno=${sys.last_errno()})')
			}
		}
		chunks_done++
		cur_next_chunk = checked_add_u64(prev_chunk, u64(chunks_done),
			'gc_stale_generations next_chunk')!
		cur_items := checked_add_u64(prev_items, u64(chunk_end),
			'gc_stale_generations items_scrubbed')!
		completed = chunk_end == pending.len
		if !completed && last_in_chunk.len > scrub_cursor_max_name_len {
			return error('gc_stale_generations: cursor leaf name exceeds ${scrub_cursor_max_name_len} bytes')
		}
		save_scrub_cursor_atomic(dir, ScrubCursor{
			completed:      completed
			chunk_size:     u32(eff_chunk)
			next_chunk:     if completed { u64(0) } else { cur_next_chunk }
			total_chunks:   if completed { u64(0) } else { total_chunks }
			scope_hash:     scope_hash
			items_scrubbed: cur_items
			last_name:      if completed { '' } else { last_in_chunk }
		})!
	}
	return ScrubPassResult{
		removed:         removed
		chunks_done:     chunks_done
		next_chunk:      if completed { u64(0) } else { cur_next_chunk }
		resumed:         load.resumed
		corrupt_reset:   load.corrupt_reset
		completed:       completed
		inspected_names: inspected
	}
}

// gc_stale_generations removes inactive `gen_*` regular files under `dir`
// coordinated by an exclusive non-blocking flock on `.gen_gc.lock`, persisting
// a CRC32C+SHA-256 checkpoint cursor atomically after each scrubbed chunk.
// Active generation entries (`active_gen` or `<active_gen>.*`) and entries
// pinned by live PID/boot_id records under `.gen_pins/` are preserved.
pub fn gc_stale_generations(dir string, active_gen string) !int {
	res := gc_stale_generations_with_chunk_limit(dir, active_gen, default_scrub_chunk_size, 0)!
	return res.removed
}
