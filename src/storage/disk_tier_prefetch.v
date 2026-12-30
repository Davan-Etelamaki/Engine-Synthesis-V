module storage

import os
import sync
import sys
import time

pub struct DiskPrefetchJob {
pub:
	idx             int
	phash           u64
	fd              int
	path            string
	offset          u64
	length          int
	crc32           u32
	expected_crc32c u32
	has_crc         bool
	sha256_sum      [32]u8
	use_o_direct    bool
	verify_sha256   bool
pub mut:
	crc_ok bool = true
}

struct DiskPrefetchWorkItem {
	ticket   &DiskPrefetchTicket = unsafe { nil }
	jobs_ptr voidptr
	ptrs_ptr voidptr
	lens_ptr voidptr
	j0       int
	j1       int
	done_ch  chan bool
}

@[heap]
pub struct DiskPrefetchTicket {
pub:
	hashes []u64
pub mut:
	mu       &sync.Mutex = sync.new_mutex()
	refcount int         = 1
	jobs     []DiskPrefetchJob
	seg_ids  []int
	ptrs     []&u8
	lens     []int
	results  [][]u8
	done_ch  chan bool
	pending  int
	done     bool
}

fn (mut t DiskPrefetchTicket) release_ref() {
	t.mu.@lock()
	if t.refcount > 0 {
		t.refcount--
	}
	t.mu.unlock()
}

pub struct DiskPrefetchRing {
pub:
	max_workers int = 4
pub mut:
	staging_bufs  [][]u8
	issued        u64
	completed     u64
	mu            &sync.Mutex = sync.new_mutex()
	work_ch       chan DiskPrefetchWorkItem
	pool_workers  []thread
	pool_started  bool
	pool_closed   bool
	sync_abuf     voidptr
	sync_abuf_cap u64
}

pub fn new_disk_prefetch_ring(max_workers int) DiskPrefetchRing {
	nw := if max_workers > 0 && max_workers <= 4 { max_workers } else { 4 }
	return DiskPrefetchRing{
		max_workers:  nw
		staging_bufs: [][]u8{}
		mu:           sync.new_mutex()
		work_ch:      chan DiskPrefetchWorkItem{cap: nw * 8}
		pool_workers: []thread{}
	}
}

fn pread_all(fd int, dst voidptr, length int, offset u64) int {
	mut total := 0
	for total < length {
		got := sys.pread(fd, unsafe { voidptr(u64(dst) + u64(total)) }, u64(length - total),
			i64(offset + u64(total)))
		if got < 0 {
			if sys.last_errno() == sys.eintr {
				continue
			}
			break
		}
		if got == 0 {
			break
		}
		total += int(got)
	}
	return total
}

fn pwrite_all(fd int, src voidptr, length int, offset u64) int {
	mut written := 0
	for written < length {
		n := sys.pwrite(fd, unsafe { voidptr(u64(src) + u64(written)) }, u64(length - written),
			i64(offset + u64(written)))
		if n < 0 {
			if sys.last_errno() == sys.eintr {
				continue
			}
			break
		}
		if n == 0 {
			break
		}
		written += int(n)
	}
	return written
}

fn disk_prefetch_exec_range(jobs_ptr voidptr, results_ptr voidptr, result_lens voidptr, j0 int, j1 int, abuf_ptr &voidptr, abuf_cap_ptr &u64) {
	mut jobs := unsafe { &DiskPrefetchJob(jobs_ptr) }
	ptrs := unsafe { &&u8(results_ptr) }
	lens := unsafe { &int(result_lens) }
	for j := j0; j < j1; j++ {
		job := unsafe { jobs[j] }
		if job.length <= 0 {
			continue
		}
		dst := unsafe { ptrs[job.idx] }
		if dst == unsafe { nil } {
			continue
		}
		mut fd := job.fd
		mut opened_tmp := false
		if fd < 0 {
			flags := if job.use_o_direct {
				sys.o_rdonly | disk_open_safe_flags | disk_o_direct
			} else {
				sys.o_rdonly | disk_open_safe_flags
			}
			fd = sys.open(job.path, flags)
			if fd < 0 && job.use_o_direct {
				fd = sys.open(job.path, sys.o_rdonly | disk_open_safe_flags)
			}
			if fd < 0 {
				unsafe {
					lens[job.idx] = 0
					jobs[j].crc_ok = false
				}
				continue
			}
			opened_tmp = true
		}
		mut total := 0
		if job.use_o_direct {
			aligned_len := int(align4k(u64(job.length)))
			if u64(aligned_len) > unsafe { *abuf_cap_ptr } {
				pm_rc, new_abuf := sys.posix_memalign(u64(4096), u64(aligned_len))
				if pm_rc == 0 && new_abuf != unsafe { nil } {
					unsafe {
						if *abuf_ptr != nil {
							sys.c_free(*abuf_ptr)
						}
						*abuf_ptr = new_abuf
						*abuf_cap_ptr = u64(aligned_len)
					}
				}
			}
			abuf := unsafe { *abuf_ptr }
			abuf_cap := unsafe { *abuf_cap_ptr }
			if abuf != unsafe { nil } && abuf_cap >= u64(aligned_len) {
				total = pread_all(fd, abuf, aligned_len, job.offset)
				if total >= job.length {
					unsafe { sys.c_memcpy(dst, abuf, u64(job.length)) }
				}
			}
			if total < job.length {
				bfd := sys.open(job.path, sys.o_rdonly | disk_open_safe_flags)
				if bfd >= 0 {
					total = pread_all(bfd, dst, job.length, job.offset)
					if sys.close(bfd) != 0 {
						eprintln('[disk_prefetch] WARN: close failed on buffered fallback ${job.path} (errno=${sys.last_errno()})')
					}
				}
			}
		} else {
			total = pread_all(fd, dst, job.length, job.offset)
		}
		if opened_tmp {
			sys.close(fd)
		}
		mut ok := total >= job.length
		if ok {
			exp_crc := if job.expected_crc32c != 0 { job.expected_crc32c } else { job.crc32 }
			if job.has_crc || exp_crc != 0 {
				ok = crc32c_ptr(dst, job.length) == exp_crc
			}
		}
		unsafe {
			lens[job.idx] = total
			jobs[j].crc_ok = ok
		}
	}
}

fn disk_prefetch_pool_worker(work_ch chan DiskPrefetchWorkItem) {
	mut abuf := unsafe { nil }
	mut abuf_cap := u64(0)
	defer {
		if abuf != unsafe { nil } {
			sys.c_free(abuf)
		}
	}
	for {
		item := <-work_ch or { break }
		disk_prefetch_exec_range(item.jobs_ptr, item.ptrs_ptr, item.lens_ptr, item.j0, item.j1,
			&abuf, &abuf_cap)
		if item.ticket != unsafe { nil } {
			mut t := unsafe { item.ticket }
			t.release_ref()
		}
		item.done_ch <- true
	}
}

fn (mut r DiskPrefetchRing) ensure_pool_started() bool {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	if r.pool_closed {
		return false
	}
	if r.pool_started {
		return true
	}
	nw := if r.max_workers > 0 && r.max_workers <= 4 { r.max_workers } else { 4 }
	if r.work_ch.cap == 0 {
		r.work_ch = chan DiskPrefetchWorkItem{cap: nw * 8}
	}
	for _ in 0 .. nw {
		r.pool_workers << spawn disk_prefetch_pool_worker(r.work_ch)
	}
	r.pool_started = true
	return true
}

pub fn (mut r DiskPrefetchRing) close() {
	r.mu.@lock()
	if r.pool_closed {
		r.mu.unlock()
		return
	}
	r.pool_closed = true
	started := r.pool_started
	workers := r.pool_workers.clone()
	r.pool_workers = []thread{}
	if started {
		r.work_ch.close()
	}
	if r.sync_abuf != unsafe { nil } {
		sys.c_free(r.sync_abuf)
		r.sync_abuf = unsafe { nil }
		r.sync_abuf_cap = 0
	}
	r.mu.unlock()
	if started && workers.len > 0 {
		workers.wait()
	}
}

pub fn (mut r DiskPrefetchRing) issue_prefetch(jobs []DiskPrefetchJob, hashes []u64) &DiskPrefetchTicket {
	mut ticket := &DiskPrefetchTicket{
		hashes:  hashes.clone()
		jobs:    jobs
		seg_ids: []int{}
		ptrs:    []&u8{len: hashes.len, init: unsafe { &u8(nil) }}
		lens:    []int{len: hashes.len, init: 0}
		results: [][]u8{len: hashes.len}
	}
	if jobs.len == 0 {
		ticket.done = true
		r.mu.@lock()
		r.issued++
		r.mu.unlock()
		return ticket
	}
	// Allocate owned per-ticket buffers (never alias shared staging_bufs across tickets).
	for job in jobs {
		if job.idx < 0 || job.idx >= hashes.len || job.length <= 0 {
			continue
		}
		ticket.results[job.idx] = []u8{len: job.length}
		ticket.ptrs[job.idx] = ticket.results[job.idx].data
	}
	max_w := if r.max_workers > 0 && r.max_workers <= 4 { r.max_workers } else { 4 }
	n_workers := if jobs.len < max_w { jobs.len } else { max_w }
	mut ran_sync := n_workers <= 1 || !r.ensure_pool_started()
	if !ran_sync {
		r.mu.@lock()
		if r.pool_closed || !r.pool_started {
			ran_sync = true
		} else {
			ticket.done_ch = chan bool{cap: n_workers}
			chunk := (ticket.jobs.len + n_workers - 1) / n_workers
			jobs_ref := ticket.jobs.data
			ptrs_ref := ticket.ptrs.data
			lens_ref := ticket.lens.data
			for w := 0; w < n_workers; w++ {
				j0 := w * chunk
				if j0 >= ticket.jobs.len {
					break
				}
				j1 := if j0 + chunk < ticket.jobs.len { j0 + chunk } else { ticket.jobs.len }
				ticket.mu.@lock()
				ticket.refcount++
				ticket.mu.unlock()
				r.work_ch <- DiskPrefetchWorkItem{
					ticket:   ticket
					jobs_ptr: jobs_ref
					ptrs_ptr: ptrs_ref
					lens_ptr: lens_ref
					j0:       j0
					j1:       j1
					done_ch:  ticket.done_ch
				}
				ticket.pending++
			}
		}
		r.mu.unlock()
	}
	if ran_sync {
		r.mu.@lock()
		if r.pool_closed {
			mut local_abuf := unsafe { nil }
			mut local_cap := u64(0)
			r.mu.unlock()
			disk_prefetch_exec_range(ticket.jobs.data, ticket.ptrs.data, ticket.lens.data, 0,
				ticket.jobs.len, &local_abuf, &local_cap)
			if local_abuf != unsafe { nil } {
				sys.c_free(local_abuf)
			}
		} else {
			disk_prefetch_exec_range(ticket.jobs.data, ticket.ptrs.data, ticket.lens.data, 0,
				ticket.jobs.len, &r.sync_abuf, &r.sync_abuf_cap)
			r.mu.unlock()
		}
		for job in ticket.jobs {
			if job.idx >= 0 && job.idx < hashes.len && (ticket.lens[job.idx] < job.length || !job.crc_ok) {
				ticket.results[job.idx] = []u8{}
			}
		}
		ticket.done = true
	}
	r.mu.@lock()
	r.issued++
	r.mu.unlock()
	return ticket
}

pub fn (mut r DiskPrefetchRing) finish_prefetch(t &DiskPrefetchTicket) [][]u8 {
	mut mt := unsafe { t }
	mt.mu.@lock()
	need_wait := !mt.done && mt.pending > 0
	wait_n := mt.pending
	mt.mu.unlock()
	if need_wait {
		for _ in 0 .. wait_n {
			_ := <-mt.done_ch
		}
	}
	mt.mu.@lock()
	mt.done = true
	mt.pending = 0
	mt.mu.unlock()
	mut out := [][]u8{cap: mt.results.len}
	for buf in mt.results {
		out << buf
	}
	for job in mt.jobs {
		if job.idx >= 0 && job.idx < out.len {
			if mt.lens[job.idx] < job.length || !job.crc_ok {
				out[job.idx] = []u8{}
			} else if job.verify_sha256 && sha256_is_nonzero(job.sha256_sum)
				&& out[job.idx].len == job.length
				&& !sha256_equal(sha256_bytes32(out[job.idx]), job.sha256_sum) {
				out[job.idx] = []u8{}
			}
		}
	}
	mt.release_ref()
	r.mu.@lock()
	r.completed++
	r.mu.unlock()
	return out
}

pub struct VolumeProbeResult {
pub:
	dir                     string
	o_direct_supported      bool
	write_bw_mb_s           f64
	read_bw_mb_s            f64
	write_lat_us            f64
	read_lat_us             f64
	recommended_queue_depth int
	probe_bytes             int
}

fn probe_volume_timed_loop(fd int, wbuf voidptr, rbuf voidptr, iter_sz int, timed_iters int, budget_ns i64, use_advise bool, tmp_path string) (bool, i64, i64, u64, u64) {
	mut w_ns, mut r_ns, mut probe_start := i64(0), i64(0), i64(0)
	mut w_total, mut r_total := u64(0), u64(0)
	mut ok_all := true
	for iter := -1; iter < timed_iters; iter++ {
		if iter == 0 {
			probe_start = time.sys_mono_now()
		} else if iter > 0 && (time.sys_mono_now() - probe_start) >= budget_ns {
			break
		}
		tw0 := time.sys_mono_now()
		wn := pwrite_all(fd, wbuf, iter_sz, 0)
		tw1 := time.sys_mono_now()
		if wn != iter_sz {
			ok_all = false
			break
		}
		if use_advise {
			advise_dontneed(fd, 0, i64(iter_sz), 'disk_tier_probe_tmp')
		}
		tr0 := time.sys_mono_now()
		rn := pread_all(fd, rbuf, iter_sz, 0)
		tr1 := time.sys_mono_now()
		if rn != iter_sz {
			if iter == -1 && use_advise {
				eprintln('[disk_prefetch] WARN: warmup read short (${rn}/${iter_sz}) on ${tmp_path}')
				continue
			}
			ok_all = false
			break
		}
		if iter >= 0 {
			w_ns += tw1 - tw0
			r_ns += tr1 - tr0
			w_total += u64(wn)
			r_total += u64(rn)
		}
	}
	return ok_all, w_ns, r_ns, w_total, r_total
}

// probe_volume probes NVMe/FS latency & bandwidth (4x 1 MiB timed after warmup, <50ms budget).
pub fn probe_volume(dir string) VolumeProbeResult {
	target_dir := if dir.len > 0 { dir } else { os.temp_dir() }
	checked_mkdir_all(target_dir, 'disk_tier_probe')
	probe_sz := 256 * 1024
	iter_sz := 1024 * 1024
	fail_res := VolumeProbeResult{
		dir:                     target_dir
		recommended_queue_depth: 2
	}
	mut tmp_path := unique_temp_path(os.join_path(target_dir, '.disk_tier_probe'))
	mut created_probe := false
	wrc, wbuf := sys.posix_memalign(u64(4096), u64(iter_sz))
	rrc, rbuf := sys.posix_memalign(u64(4096), u64(iter_sz))
	if wrc != 0 || rrc != 0 || wbuf == unsafe { nil } || rbuf == unsafe { nil } {
		if wbuf != unsafe { nil } {
			sys.c_free(wbuf)
		}
		if rbuf != unsafe { nil } {
			sys.c_free(rbuf)
		}
		return fail_res
	}
	defer {
		sys.c_free(wbuf)
		sys.c_free(rbuf)
		if created_probe {
			remove_tmp_checked(tmp_path, 'disk_tier_probe_tmp')
		}
	}
	unsafe {
		wp := &u8(wbuf)
		for i := 0; i < iter_sz; i++ {
			wp[i] = u8((i * 31 + 17) & 0xff)
		}
		sys.c_memset(rbuf, 0, u64(iter_sz))
	}
	mut o_direct_ok := false
	mut fd := sys.open_mode(tmp_path,
		sys.o_rdwr | sys.o_creat | sys.o_excl | disk_open_safe_flags | disk_o_direct, u32(0o600))
	mut w_ns, mut r_ns := i64(0), i64(0)
	mut w_total, mut r_total := u64(0), u64(0)
	mut ok_all := false
	if fd >= 0 {
		created_probe = true
		ok_all, w_ns, r_ns, w_total, r_total = probe_volume_timed_loop(fd, wbuf, rbuf,
			iter_sz, 4, i64(50) * 1_000_000, false, tmp_path)
		o_direct_ok = ok_all && w_total > 0 && r_total > 0
		if sys.close(fd) != 0 {
			eprintln('[disk_prefetch] WARN: close failed on O_DIRECT probe ${tmp_path} (errno=${sys.last_errno()})')
		}
	}
	if !o_direct_ok {
		w_ns, r_ns, w_total, r_total = 0, 0, 0, 0
		if created_probe {
			remove_tmp_checked(tmp_path, 'disk_tier_probe_tmp')
			created_probe = false
		}
		tmp_path = unique_temp_path(os.join_path(target_dir, '.disk_tier_probe'))
		fd = sys.open_mode(tmp_path,
			sys.o_rdwr | sys.o_creat | sys.o_excl | disk_open_safe_flags, u32(0o600))
		if fd < 0 {
			return fail_res
		}
		created_probe = true
		_, w_ns, r_ns, w_total, r_total = probe_volume_timed_loop(fd, wbuf, rbuf, iter_sz,
			4, i64(50) * 1_000_000, true, tmp_path)
		if sys.close(fd) != 0 {
			eprintln('[disk_prefetch] WARN: close failed on buffered probe ${tmp_path} (errno=${sys.last_errno()})')
		}
	}
	if w_total == 0 || r_total == 0 {
		return fail_res
	}
	w_ns = if w_ns <= 0 { i64(1000) } else { w_ns }
	r_ns = if r_ns <= 0 { i64(1000) } else { r_ns }
	w_us := (f64(w_ns) / 1000.0) * (f64(probe_sz) / f64(w_total))
	r_us := (f64(r_ns) / 1000.0) * (f64(probe_sz) / f64(r_total))
	w_bw := (f64(w_total) / (1024.0 * 1024.0)) / (f64(w_ns) / 1.0e9)
	r_bw := (f64(r_total) / (1024.0 * 1024.0)) / (f64(r_ns) / 1.0e9)
	mut qd := 2
	if r_bw >= 1500.0 || r_us < 250.0 {
		qd = 8
	} else if r_bw >= 500.0 || r_us < 600.0 {
		qd = 6
	} else if r_bw >= 200.0 || r_us < 1500.0 {
		qd = 4
	}
	return VolumeProbeResult{
		dir:                     target_dir
		o_direct_supported:      o_direct_ok
		write_bw_mb_s:           w_bw
		read_bw_mb_s:            r_bw
		write_lat_us:            w_us
		read_lat_us:             r_us
		recommended_queue_depth: qd
		probe_bytes:             probe_sz
	}
}

const aligned_ring_default_slots = 16
const aligned_ring_default_slot_bytes = 64 * 1024

// AlignedRingAllocator implements a 4096-byte-aligned ring allocator
// (Kormanyos, Real-Time C++, 3rd ed., Ch. 10 §10.5) over a single contiguous
// pre-allocated arena for hot O_DIRECT scratch buffers.
struct AlignedRingAllocator {
mut:
	base      voidptr
	slot_size int
	slots     int
	cursor    int
	in_use    u32
}

fn (mut r AlignedRingAllocator) ensure_init() bool {
	if r.base != unsafe { nil } {
		return true
	}
	align := o_direct_align_bytes()
	if align == 0 || (align & (align - 1)) != 0 || align > u64(0x7fffffff) {
		r.base = unsafe { nil }
		return false
	}
	r.slot_size = if u64(aligned_ring_default_slot_bytes) < align {
		int(align)
	} else {
		aligned_ring_default_slot_bytes
	}
	r.slots = aligned_ring_default_slots
	total := u64(r.slot_size) * u64(r.slots)
	pm_rc, mem := sys.posix_memalign(align, total)
	if pm_rc == 0 && mem != unsafe { nil } {
		r.base = mem
		r.cursor = 0
		r.in_use = 0
		return true
	}
	r.base = unsafe { nil }
	return false
}

fn (mut r AlignedRingAllocator) acquire(aligned_need int) (voidptr, int) {
	if aligned_need <= 0 {
		return unsafe { nil }, 0
	}
	if !r.ensure_init() || aligned_need > r.slot_size {
		return unsafe { nil }, 0
	}
	for i := 0; i < r.slots; i++ {
		idx := (r.cursor + i) % r.slots
		bit := u32(1) << u32(idx)
		if (r.in_use & bit) == 0 {
			r.in_use |= bit
			r.cursor = (idx + 1) % r.slots
			ptr := unsafe { voidptr(&u8(r.base) + idx * r.slot_size) }
			return ptr, r.slot_size
		}
	}
	return unsafe { nil }, 0
}

fn (mut r AlignedRingAllocator) release(ptr voidptr) bool {
	if r.base == unsafe { nil } || ptr == unsafe { nil } || r.slot_size <= 0 || r.slots <= 0 {
		return false
	}
	base_addr := u64(r.base)
	p_addr := u64(ptr)
	arena_bytes := u64(r.slot_size) * u64(r.slots)
	if p_addr >= base_addr && p_addr < base_addr + arena_bytes {
		idx := int((p_addr - base_addr) / u64(r.slot_size))
		if idx >= 0 && idx < r.slots {
			r.in_use &= ~(u32(1) << u32(idx))
		}
		return true
	}
	return false
}

fn (mut r AlignedRingAllocator) clear() {
	if r.base != unsafe { nil } {
		sys.c_free(r.base)
		r.base = unsafe { nil }
	}
	r.cursor = 0
	r.in_use = 0
}

struct AlignedBounceBuf {
	ptr voidptr
	cap int
}

struct LruSeedItem {
	phash       u64
	last_access u64
}
