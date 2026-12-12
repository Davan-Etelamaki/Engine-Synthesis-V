module server

import cognition
import config
import cuda
import io
import json2
import model
import net
import net.http
import os
import scheduler
import strings
import substrate
import sync
import sync.stdatomic
import time
import tokenizer

#include <poll.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <errno.h>
#include <pthread.h>
#include <unistd.h>
#include <fcntl.h>

struct C.pollfd {
	fd      int
	events  i16
	revents i16
}

fn C.poll(fds &C.pollfd, nfds u64, timeout int) int
fn C.recv(sockfd i32, buf voidptr, len uint, flags i32) i32
fn C.setsockopt(sockfd int, level int, optname int, optval voidptr, optlen u32) int
fn C.shutdown(sockfd int, how int) int
fn C.pthread_self() uint
fn C.pipe(fds &i32) i32
fn C.fcntl(fd i32, cmd i32, arg i32) i32
fn C.write(fd i32, buf voidptr, count u64) i64
fn C.read(fd i32, buf voidptr, count u64) i64
fn C.close(fd i32) i32

// ===== D1-15: Out-of-band Non-blocking Cancel Pipe + ABA-safe cancel_epoch =====

@[heap]
pub struct CancelPipe {
pub mut:
	read_fd    int = -1
	write_fd   int = -1
	epoch      i64 = 1
	mu         sync.Mutex
	job_epochs map[int]i64
	signals    u64
}

pub fn new_cancel_pipe() &CancelPipe {
	mut fds := [2]i32{}
	mut rfd := -1
	mut wfd := -1
	if C.pipe(&fds[0]) == 0 {
		rfd = int(fds[0])
		wfd = int(fds[1])
		for fd in [rfd, wfd] {
			flags := C.fcntl(i32(fd), i32(C.F_GETFL), i32(0))
			if flags >= 0 {
				C.fcntl(i32(fd), i32(C.F_SETFL), flags | i32(C.O_NONBLOCK))
			}
			fdflags := C.fcntl(i32(fd), i32(C.F_GETFD), i32(0))
			if fdflags >= 0 {
				C.fcntl(i32(fd), i32(C.F_SETFD), fdflags | i32(C.FD_CLOEXEC))
			}
		}
	}
	return &CancelPipe{
		read_fd:    rfd
		write_fd:   wfd
		epoch:      1
		job_epochs: map[int]i64{}
	}
}

pub fn (mut cp CancelPipe) register_job(job_id int) i64 {
	ep := stdatomic.add_i64(&cp.epoch, 1)
	cp.mu.@lock()
	cp.job_epochs[job_id] = ep
	cp.mu.unlock()
	return ep
}

pub fn (mut cp CancelPipe) signal_cancel(job_id int, expected_epoch i64) bool {
	if expected_epoch <= 0 {
		return false
	}
	cp.mu.@lock()
	cur := cp.job_epochs[job_id] or { i64(0) }
	if cur != expected_epoch {
		cp.mu.unlock()
		return false
	}
	cp.job_epochs.delete(job_id)
	cp.signals++
	wfd := cp.write_fd
	cp.mu.unlock()
	stdatomic.add_i64(&cp.epoch, 1)
	if wfd >= 0 {
		b := u8(1)
		_ = C.write(i32(wfd), &b, u64(1))
	}
	return true
}

pub fn (mut cp CancelPipe) is_cancelled(job_id int, expected_epoch i64) bool {
	if expected_epoch <= 0 {
		return false
	}
	cp.mu.@lock()
	cur := cp.job_epochs[job_id] or { i64(0) }
	cp.mu.unlock()
	return cur != expected_epoch
}

pub fn (mut cp CancelPipe) unregister_job(job_id int, expected_epoch i64) {
	if expected_epoch <= 0 {
		return
	}
	cp.mu.@lock()
	if cur := cp.job_epochs[job_id] {
		if cur == expected_epoch {
			cp.job_epochs.delete(job_id)
		}
	}
	cp.mu.unlock()
}

fn (mut cp CancelPipe) drain_pipe() int {
	rfd := cp.read_fd
	if rfd < 0 {
		return 0
	}
	mut total := 0
	mut buf := [64]u8{}
	for {
		n := C.read(i32(rfd), &buf[0], u64(64))
		if n <= 0 {
			break
		}
		total += int(n)
	}
	return total
}

pub fn (mut cp CancelPipe) close() {
	cp.mu.@lock()
	rfd := cp.read_fd
	wfd := cp.write_fd
	cp.read_fd = -1
	cp.write_fd = -1
	cp.job_epochs.clear()
	cp.mu.unlock()
	if rfd >= 0 {
		C.close(i32(rfd))
	}
	if wfd >= 0 {
		C.close(i32(wfd))
	}
}

// ===== D1-14: RFC 9112 §9.6 drain_before_close =====

pub fn drain_before_close_fd(fd int, max_bytes int) int {
	if fd < 0 {
		return 0
	}
	cap_bytes := if max_bytes > 0 { max_bytes } else { 65536 }
	_ = C.shutdown(fd, C.SHUT_WR)
	mut drained := 0
	mut buf := [4096]u8{}
	for drained < cap_bytes {
		mut pfd := C.pollfd{
			fd:      fd
			events:  i16(C.POLLIN)
			revents: 0
		}
		rc := C.poll(&pfd, 1, 10)
		if rc <= 0 || (pfd.revents & i16(C.POLLIN)) == 0 {
			break
		}
		mut want := cap_bytes - drained
		if want > 4096 {
			want = 4096
		}
		n := C.recv(fd, &buf[0], uint(want), C.MSG_DONTWAIT)
		if n <= 0 {
			break
		}
		drained += int(n)
	}
	return drained
}

fn drain_before_close(mut conn net.TcpConn, max_bytes int) int {
	return drain_before_close_fd(conn.handle, max_bytes)
}

fn enable_tcp_nodelay(conn &net.TcpConn) {
	if conn.handle < 0 {
		return
	}
	one := int(1)
	C.setsockopt(conn.handle, C.IPPROTO_TCP, C.TCP_NODELAY, &one, u32(sizeof(int)))
}

pub fn is_fd_peer_closed(fd int) bool {
	if fd < 0 {
		return false
	}
	mut pfd := C.pollfd{
		fd:      fd
		events:  i16(C.POLLIN | C.POLLERR | C.POLLHUP | C.POLLRDHUP)
		revents: 0
	}
	rc := C.poll(&pfd, 1, 0)
	if rc <= 0 {
		return false
	}
	if (pfd.revents & i16(C.POLLERR | C.POLLHUP | C.POLLRDHUP | C.POLLNVAL)) != 0 {
		return true
	}
	if (pfd.revents & i16(C.POLLIN)) != 0 {
		mut b := u8(0)
		n := C.recv(fd, &b, 1, C.MSG_PEEK | C.MSG_DONTWAIT)
		if n == 0 {
			return true
		}
		if n < 0 {
			err_no := C.errno
			if err_no != C.EAGAIN && err_no != C.EWOULDBLOCK && err_no != C.EINTR {
				return true
			}
		}
	}
	return false
}

pub fn is_tcp_peer_closed(conn &net.TcpConn) bool {
	return is_fd_peer_closed(conn.handle)
}

fn (mut h Handler) set_thread_conn_fd(fd int) {
	tid := u64(C.pthread_self())
	h.conn_fds_mu.@lock()
	h.conn_fds[tid] = fd
	h.conn_fds_mu.unlock()
}

fn (mut h Handler) clear_thread_conn_fd() {
	tid := u64(C.pthread_self())
	h.conn_fds_mu.@lock()
	h.conn_fds.delete(tid)
	h.conn_fds_mu.unlock()
}

fn (mut h Handler) get_thread_conn_fd() int {
	tid := u64(C.pthread_self())
	h.conn_fds_mu.@lock()
	fd := h.conn_fds[tid] or { -1 }
	h.conn_fds_mu.unlock()
	return fd
}

fn (mut h Handler) run_serialized(work fn ()) {
	if h.owner != unsafe { nil } {
		h.owner.run_barrier(work)
	} else {
		h.mu.@lock()
		work()
		h.mu.unlock()
	}
}

fn (mut h Handler) handle_snapshots(req http.Request, query map[string]string) http.Response {
	if req.method == .post {
		mut page_ids := []int{}
		mut num_toks := 0
		mut gdn_slot := -1
		if req.data.trim_space().len > 0 {
			m := decode_json_object(req.data) or {
				return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			if pids := m['page_ids'] {
				for p in pids.as_array() {
					page_ids << p.int()
				}
			}
			num_toks = (m['num_toks'] or { json2.Any(0) }).int()
			gdn_slot = (m['gdn_slot'] or { json2.Any(-1) }).int()
		}
		mut resp := http.Response{}
		mut pt_ref := h.pt
		mut resp_ptr := &resp
		h.run_serialized(fn [mut pt_ref, page_ids, num_toks, gdn_slot, mut resp_ptr] () {
			for pid in page_ids {
				if pid < 0 || pid >= pt_ref.pages.len {
					unsafe {
						*resp_ptr = err_resp(.bad_request, 'Invalid page_id ${pid}', 'invalid_page_id')
					}
					return
				}
			}
			snap_id := pt_ref.create_snapshot(page_ids, num_toks, gdn_slot)
			unsafe {
				*resp_ptr = json_resp(.ok, '{"snapshot_id":${snap_id},"num_toks":${num_toks},"page_count":${page_ids.len},"active_snapshots":${pt_ref.snapshots.len}}')
			}
		})
		return resp
	}
	if req.method == .delete {
		mut sid := 0
		if sid_q := query['snapshot_id'] {
			sid = sid_q.int()
		} else if req.data.trim_space().len > 0 {
			m := decode_json_object(req.data) or {
				return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			sid = (m['snapshot_id'] or { json2.Any(0) }).int()
		}
		mut resp := http.Response{}
		mut pt_ref := h.pt
		mut resp_ptr := &resp
		h.run_serialized(fn [mut pt_ref, sid, mut resp_ptr] () {
			if sid !in pt_ref.snapshots {
				unsafe {
					*resp_ptr = err_resp(.not_found, 'Snapshot ${sid} not found', 'snapshot_not_found')
				}
				return
			}
			pt_ref.release_snapshot(sid)
			unsafe {
				*resp_ptr = json_resp(.ok, '{"released":${sid},"active_snapshots":${pt_ref.snapshots.len}}')
			}
		})
		return resp
	}
	if req.method != .get {
		return err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	mut resp := http.Response{}
	mut pt_ref := h.pt
	mut resp_ptr := &resp
	h.run_serialized(fn [mut pt_ref, mut resp_ptr] () {
		mut items := []string{}
		mut keys := pt_ref.snapshots.keys()
		keys.sort()
		for sid in keys {
			snap := pt_ref.snapshots[sid] or { continue }
			mut pids_s := []string{cap: snap.page_ids.len}
			for pid in snap.page_ids {
				pids_s << pid.str()
			}
			items << '{"id":${snap.id},"num_toks":${snap.num_toks},"gdn_slot":${snap.gdn_slot},"page_ids":[${pids_s.join(',')}]}'
		}
		unsafe {
			*resp_ptr = json_resp(.ok, '{"active_snapshots":${pt_ref.snapshots.len},"snapshots":[${items.join(',')}]}')
		}
	})
	return resp
}

fn (mut h Handler) handle_kv_export(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/kv/export', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	snap_id := (m['snapshot_id'] or { json2.Any(0) }).int()
	job_id := (m['job_id'] or { json2.Any(0) }).int()
	if snap_id <= 0 && job_id <= 0 {
		return err_resp(.bad_request, 'snapshot_id or job_id is required', 'missing_id')
	}
	mut resp := http.Response{}
	mut pt_ref := h.pt
	mut resp_ptr := &resp
	h.run_serialized(fn [mut pt_ref, snap_id, job_id, mut resp_ptr] () {
		mut page_ids := []int{}
		mut seq_len := 0
		if snap_id > 0 {
			snap := pt_ref.snapshots[snap_id] or {
				unsafe {
					*resp_ptr = err_resp(.not_found, 'Snapshot ${snap_id} not found', 'snapshot_not_found')
				}
				return
			}
			page_ids = snap.page_ids.clone()
			seq_len = snap.num_toks
		} else {
			pids := pt_ref.seq_pages[job_id] or {
				unsafe {
					*resp_ptr = err_resp(.not_found, 'Job ${job_id} not found', 'job_not_found')
				}
				return
			}
			page_ids = pids.clone()
			seq_len = pt_ref.seq_lens[job_id] or { 0 }
		}
		mut hashes_json := []string{cap: page_ids.len}
		for pid in page_ids {
			if pid >= 0 && pid < pt_ref.pages.len {
				hashes_json << jstr('${pt_ref.pages[pid].phash:016x}')
			} else {
				hashes_json << jstr('0000000000000000')
			}
		}
		unsafe {
			*resp_ptr = json_resp(.ok, '{"snapshot_id":${snap_id},"job_id":${job_id},"page_size":${pt_ref.page_size},"seq_len":${seq_len},"page_count":${hashes_json.len},"page_hashes":[${hashes_json.join(',')}]}')
		}
	})
	return resp
}

fn (mut h Handler) handle_kv_import(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/kv/import', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	snap_id := (m['snapshot_id'] or { json2.Any(0) }).int()
	if snap_id <= 0 {
		return err_resp(.bad_request, 'snapshot_id is required', 'missing_snapshot_id')
	}
	raw_hashes := m['page_hashes'] or {
		return err_resp(.bad_request, 'page_hashes array is required', 'missing_page_hashes')
	}
	hash_arr := raw_hashes.as_array()
	if hash_arr.len == 0 {
		return err_resp(.bad_request, 'page_hashes must be non-empty', 'empty_page_hashes')
	}
	mut parsed_hashes := []string{cap: hash_arr.len}
	for item in hash_arr {
		hs := item.str().trim_space().to_lower()
		if hs.len == 0 {
			return err_resp(.bad_request, 'Invalid empty page hash in manifest', 'invalid_page_hash')
		}
		parsed_hashes << hs
	}
	req_page_size := (m['page_size'] or { json2.Any(0) }).int()
	seq_len := (m['seq_len'] or { json2.Any(0) }).int()
	mut resp := http.Response{}
	mut pt_ref := h.pt
	mut resp_ptr := &resp
	h.run_serialized(fn [mut pt_ref, snap_id, req_page_size, seq_len, parsed_hashes, mut resp_ptr] () {
		if req_page_size > 0 && req_page_size != pt_ref.page_size {
			unsafe {
				*resp_ptr = err_resp(.bad_request, 'page_size mismatch: got ${req_page_size}, expected ${pt_ref.page_size}', 'page_size_mismatch')
			}
			return
		}
		mut local_hashes := map[string]bool{}
		for p in pt_ref.pages {
			if p.state != .free_page && p.phash != 0 {
				local_hashes['${p.phash:016x}'] = true
			}
		}
		for ph, _ in pt_ref.ram_pages {
			local_hashes['${ph:016x}'] = true
		}
		for ph, _ in pt_ref.disk_pages {
			local_hashes['${ph:016x}'] = true
		}
		mut matched := 0
		for hs in parsed_hashes {
			if hs in local_hashes {
				matched++
			}
		}
		unsafe {
			*resp_ptr = json_resp(.ok, '{"ok":true,"status":"imported","snapshot_id":${snap_id},"page_count":${parsed_hashes.len},"matched_pages":${matched},"seq_len":${seq_len},"page_size":${pt_ref.page_size}}')
		}
	})
	return resp
}

struct ClientTokenBucket {
mut:
	tokens      f64
	last_refill u64
}

@[heap]
struct RateLimiter {
mut:
	mu      sync.Mutex
	buckets map[string]ClientTokenBucket
}

const global_rate_limiter = &RateLimiter{}

fn rate_limit_rps_from_env() f64 {
	raw := os.getenv('ESV_RATE_LIMIT_RPS').trim_space()
	if raw.len == 0 {
		return 0.0
	}
	v := raw.f64()
	return if v > 0.0 { v } else { 0.0 }
}

fn rate_limit_allow_client(client_key string) bool {
	rps := rate_limit_rps_from_env()
	if rps <= 0.0 {
		return true
	}
	key := if client_key.len > 0 { client_key } else { 'local' }
	burst := if rps < 1.0 { 1.0 } else { rps }
	now_ns := time.sys_mono_now()
	mut rl := unsafe { global_rate_limiter }
	rl.mu.@lock()
	defer {
		rl.mu.unlock()
	}
	if rl.buckets.len > 4096 {
		rl.buckets.clear()
	}
	mut b := rl.buckets[key] or {
		ClientTokenBucket{
			tokens:      burst
			last_refill: now_ns
		}
	}
	if now_ns > b.last_refill {
		elapsed_s := f64(now_ns - b.last_refill) / 1e9
		b.tokens += elapsed_s * rps
		if b.tokens > burst {
			b.tokens = burst
		}
		b.last_refill = now_ns
	}
	if b.tokens < 1.0 {
		rl.buckets[key] = b
		return false
	}
	b.tokens -= 1.0
	rl.buckets[key] = b
	return true
}

pub fn rate_limit_reset() {
	mut rl := unsafe { global_rate_limiter }
	rl.mu.@lock()
	rl.buckets.clear()
	rl.mu.unlock()
}

fn request_client_key(req http.Request, fallback string) string {
	if xff := req.header.get_custom('X-Forwarded-For') {
		first := xff.all_before(',').trim_space()
		if first.len > 0 {
			return first
		}
	}
	if xri := req.header.get_custom('X-Real-IP') {
		t := xri.trim_space()
		if t.len > 0 {
			return t
		}
	}
	return if fallback.len > 0 { fallback } else { 'local' }
}

fn (mut h Handler) handle_kv_pivot(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/kv/pivot', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	split_layer := (m['split_layer'] or { json2.Any(0) }).int()
	if split_layer < 0 {
		return err_resp(.bad_request, 'split_layer must be >= 0', 'invalid_split_layer')
	}
	snapshot_id := (m['snapshot_id'] or { json2.Any('') }).str().trim_space()
	prefill_load := (m['prefill_load'] or { json2.Any(0.0) }).f64()
	decode_load := (m['decode_load'] or { json2.Any(0.0) }).f64()
	total_load := prefill_load + decode_load
	mut recommended := split_layer
	if total_load > 0.0 {
		ratio := decode_load / total_load
		if split_layer > 0 {
			recommended = int(f64(split_layer) * (0.5 + ratio))
		} else if decode_load > prefill_load {
			recommended = 1
		}
	}
	if recommended < 0 {
		recommended = 0
	}
	return json_resp(.ok, '{"ok":true,"status":"pivoted","snapshot_id":${jstr(snapshot_id)},"split_layer":${split_layer},"recommended_split_layer":${recommended},"prefill_load":${prefill_load:.4f},"decode_load":${decode_load:.4f}}')
}

pub struct WiringAlarm {
pub:
	subsystem string
	code      string
	severity  string
	message   string
}

pub struct WiringAlarmInput {
pub:
	cfg                  config.RuntimeConfig
	has_model            bool
	dflash_ready         bool
	dflash_block_size    int
	dflash_drafts        u64
	dflash_ctx_appends   u64
	has_disk             bool
	requests_total       u64
	decode_tokens_total  u64
	active_jobs          int
	faulted_jobs_total   u64
	draft_proposed_total u64
	draft_accepted_total u64
	vllm_ttft_count      u64
	eager_fallback       bool
}

pub fn evaluate_wiring_alarms_from_input(inp WiringAlarmInput) []WiringAlarm {
	mut alarms := []WiringAlarm{}
	want_dflash := inp.cfg.dflash_model_dir.len > 0 || inp.cfg.draft_model_dir.len > 0
		|| inp.cfg.draft_mode == 'dflash'
	if want_dflash && !inp.dflash_ready && inp.has_model {
		alarms << WiringAlarm{
			subsystem: 'dflash'
			code:      'dflash_configured_not_loaded'
			severity:  'CRITICAL'
			message:   'DFlash2 configured/requested but drafter is NOT GPU-ready'
		}
	}
	if inp.dflash_ready && inp.dflash_drafts >= 4 && inp.dflash_ctx_appends == 0 {
		alarms << WiringAlarm{
			subsystem: 'dflash'
			code:      'dflash_zero_context_kv'
			severity:  'CRITICAL'
			message:   'DFlash2 is drafting (${inp.dflash_drafts} calls) but context KV ring has 0 appends'
		}
	}
	if inp.dflash_ready && inp.dflash_drafts >= 16 && inp.draft_proposed_total >= 16
		&& inp.draft_accepted_total == 0 {
		alarms << WiringAlarm{
			subsystem: 'dflash'
			code:      'dflash_zero_acceptance'
			severity:  'CRITICAL'
			message:   'DFlash2 has 0% acceptance across ${inp.draft_proposed_total} proposed tokens'
		}
	}
	if inp.dflash_ready && inp.decode_tokens_total >= 32 && inp.dflash_drafts == 0 {
		alarms << WiringAlarm{
			subsystem: 'dflash'
			code:      'dflash_drafts_inert'
			severity:  'CRITICAL'
			message:   'DFlash2 is GPU-ready but 0 drafts fired after ${inp.decode_tokens_total} decode tokens'
		}
	}
	if inp.dflash_ready && inp.cfg.draft_mode == 'dflash' && inp.dflash_block_size > 2
		&& inp.cfg.draft_tokens > 0 && inp.cfg.draft_tokens < inp.dflash_block_size - 1 {
		alarms << WiringAlarm{
			subsystem: 'dflash'
			code:      'dflash_truncated_width'
			severity:  'CRITICAL'
			message:   'DFlash2 block_size=${inp.dflash_block_size} truncated by draft_tokens=${inp.cfg.draft_tokens}'
		}
	}
	if inp.cfg.draft_mode != 'off' && inp.decode_tokens_total >= 64 && inp.draft_proposed_total == 0
		&& inp.active_jobs <= 1 {
		alarms << WiringAlarm{
			subsystem: 'speculation'
			code:      'spec_dead_under_load'
			severity:  'CRITICAL'
			message:   'Speculation armed (draft_mode=${inp.cfg.draft_mode}) but 0 draft tokens proposed after ${inp.decode_tokens_total} decode tokens'
		}
	}
	if inp.cfg.disk_cache_mb > 0 && !inp.has_disk && inp.has_model {
		alarms << WiringAlarm{
			subsystem: 'storage'
			code:      'disk_tier_configured_not_mounted'
			severity:  'CRITICAL'
			message:   'disk_cache_mb=${inp.cfg.disk_cache_mb} configured but DiskTier is not mounted'
		}
	}
	if inp.requests_total >= 5 && inp.vllm_ttft_count == 0 {
		alarms << WiringAlarm{
			subsystem: 'telemetry'
			code:      'vllm_histograms_inert'
			severity:  'CRITICAL'
			message:   '${inp.requests_total} requests served but vLLM TTFT histogram count is 0'
		}
	}
	if inp.eager_fallback && inp.decode_tokens_total >= 32 {
		alarms << WiringAlarm{
			subsystem: 'recovery'
			code:      'eager_fallback_stuck'
			severity:  'CRITICAL'
			message:   'CUDA graph recovery stuck in eager fallback after ${inp.decode_tokens_total} decode tokens'
		}
	}
	if inp.faulted_jobs_total > 0 {
		alarms << WiringAlarm{
			subsystem: 'engine'
			code:      'faulted_jobs_nonzero'
			severity:  'CRITICAL'
			message:   '${inp.faulted_jobs_total} faulted jobs recorded'
		}
	}
	return alarms
}

fn wiring_alarms_json(alarms []WiringAlarm) string {
	if alarms.len == 0 {
		return '[]'
	}
	mut items := []string{cap: alarms.len}
	for a in alarms {
		items << '{"subsystem":${jstr(a.subsystem)},"code":${jstr(a.code)},"severity":${jstr(a.severity)},"message":${jstr(a.message)}}'
	}
	return '[${items.join(',')}]'
}

fn (mut h Handler) log_new_wiring_alarms(alarms []WiringAlarm) {
	if alarms.len == 0 {
		return
	}
	h.metrics.mu.@lock()
	defer {
		h.metrics.mu.unlock()
	}
	for a in alarms {
		if !h.metrics.alarm_logged[a.code] {
			h.metrics.alarm_logged[a.code] = true
			eprintln('[WIRING-ALARM][${a.severity}][${a.subsystem}] ${a.code}: ${a.message}')
		}
	}
}

fn (mut h Handler) collect_wiring_alarms(cfg config.RuntimeConfig, sched_m scheduler.SchedulerMetrics, req_tot u64, acc_tot u64, prop_tot u64, dflash_drafts u64, dflash_ctx_appends u64, eager_fb bool) []WiringAlarm {
	has_mdl := h.opts.model != unsafe { nil }
	df_ready := has_mdl && h.opts.model.dflash_ready()
	df_bs := if df_ready { h.opts.model.dflash.cfg.block_size } else { 0 }
	mut p3 := p3_compat_state()
	p3.mu.@lock()
	vllm_ttft_n := p3.ttft_hist_count
	p3.mu.unlock()
	alarms := evaluate_wiring_alarms_from_input(WiringAlarmInput{
		cfg:                  cfg
		has_model:            has_mdl
		dflash_ready:         df_ready
		dflash_block_size:    df_bs
		dflash_drafts:        dflash_drafts
		dflash_ctx_appends:   dflash_ctx_appends
		has_disk:             h.disk != unsafe { nil }
		requests_total:       req_tot
		decode_tokens_total:  sched_m.total_decode_tokens
		active_jobs:          sched_m.active_jobs
		faulted_jobs_total:   sched_m.faulted_jobs
		draft_proposed_total: prop_tot
		draft_accepted_total: acc_tot
		vllm_ttft_count:      vllm_ttft_n
		eager_fallback:       eager_fb
	})
	h.log_new_wiring_alarms(alarms)
	return alarms
}

fn (mut h Handler) handle_metrics(req http.Request, query map[string]string) http.Response {
	cfg := h.cfg_store.snapshot()
	mut used_pages := 0
	mut disk_bytes := u64(0)
	mut sched_m := h.sched.metrics()
	mut rider_txt := ''
	if h.owner != unsafe { nil } {
		mut pt_ref := h.pt
		mut disk_ref := h.disk
		mut sched_ref := h.sched
		mut up_ptr := &used_pages
		mut db_ptr := &disk_bytes
		mut sm_ptr := &sched_m
		mut rt_ptr := &rider_txt
		h.owner.run_barrier(fn [mut pt_ref, mut disk_ref, mut sched_ref, mut up_ptr, mut db_ptr, mut sm_ptr, mut rt_ptr] () {
			mut up := 0
			for p in pt_ref.pages {
				if p.state != .free_page {
					up++
				}
			}
			db := if disk_ref != unsafe { nil } { disk_ref.stats().used_bytes } else { u64(0) }
			unsafe {
				*up_ptr = up
				*db_ptr = db
				*sm_ptr = sched_ref.metrics()
				*rt_ptr = sched_ref.export_prometheus()
			}
		})
	} else {
		h.mu.@lock()
		for p in h.pt.pages {
			if p.state != .free_page {
				used_pages++
			}
		}
		disk_bytes = if h.disk != unsafe { nil } { h.disk.stats().used_bytes } else { u64(0) }
		sched_m = h.sched.metrics()
		rider_txt = h.sched.export_prometheus()
		h.mu.unlock()
	}

	h.metrics.mu.@lock()
	req_tot := h.metrics.requests_total
	comp_toks := h.metrics.completion_tokens_total
	dec_ms := h.metrics.decode_ms_sum
	ttft_ms := if h.metrics.ttft_samples > 0 {
		h.metrics.ttft_ms_sum / f64(h.metrics.ttft_samples)
	} else if h.metrics.last_ttft_ms > 0.0 {
		h.metrics.last_ttft_ms
	} else {
		0.0
	}
	ld_tps := h.metrics.last_decode_tps
	hook_acc := h.metrics.hook_accepted_draft
	hook_prop := h.metrics.hook_proposed_draft
	hook_gs_h := h.metrics.hook_gs_hits
	hook_gs_l := h.metrics.hook_gs_lookups
	hook_gdn := h.metrics.hook_gdn_discards
	tpl_ff_chunks := h.metrics.tpl_ff_chunks
	tpl_ff_toks := h.metrics.tpl_ff_tokens
	dflash_drafts := h.metrics.dflash_drafts_total
	dflash_trimmed := h.metrics.dflash_trimmed_tokens_total
	dflash_ctx_appends := h.metrics.dflash_ctx_kv_appends_total
	dflash_avg_us := h.metrics.dflash_avg_draft_us
	h.metrics.mu.unlock()

	radix_hits := sched_m.radix_prefix_hits
	radix_toks := sched_m.radix_prefix_tokens
	radix_pages := sched_m.radix_cached_pages

	// Two DISJOINT populations are summed, never two views of one event: the
	// scheduler's engine-wide ledger (`sched_m`, snapshotted under h.mu above)
	// plus the injection-seam ledger (results produced by ServerOptions.infer_fn,
	// which the scheduler never observed). On any real path the seam ledger is
	// zero, so these legacy gauges now equal the appended rider series by
	// construction — es_draft_accepted_total / es_draft_proposed_total /
	// es_gs_lookup_hits_total / es_gs_misses_total / es_rewinds_total — instead
	// of sitting exactly one duplicate above them.
	acc_tot := hook_acc + sched_m.acc_a
	prop_tot := hook_prop + sched_m.acc_w
	acc_rate := if prop_tot > 0 {
		f64(acc_tot) / f64(prop_tot)
	} else {
		0.0
	}
	gs_h_tot := hook_gs_h + sched_m.gs_hits
	gs_l_tot := hook_gs_l + sched_m.gs_hits + sched_m.gs_misses
	gs_rate := if gs_l_tot > 0 {
		f64(gs_h_tot) / f64(gs_l_tot)
	} else {
		0.0
	}
	gdn_discards := hook_gdn + sched_m.rewinds
	// Active-jobs gauge = the scheduler's own live job set, which is the truth
	// under the owner loop (requests may be queued ahead of admission).
	// h.metrics.active_jobs stays exactly what /health has always reported:
	// in-flight HTTP requests.
	active_j := sched_m.active_jobs

	eager_fb := h.sched.recovery.is_eager_fallback()
	alarms := h.collect_wiring_alarms(cfg, sched_m, req_tot, acc_tot, prop_tot, dflash_drafts,
		dflash_ctx_appends, eager_fb)
	alarms_json := wiring_alarms_json(alarms)

	tok_per_sec := if dec_ms > 0.0 {
		f64(comp_toks) / (dec_ms / 1000.0)
	} else if ld_tps > 0.0 {
		ld_tps
	} else {
		0.0
	}
	accept_hdr := req.header.get(.accept) or { '' }
	want_json := (query['format'] or { '' }) == 'json' || accept_hdr.contains('application/json')
	if want_json {
		return json_resp(.ok, '{"epoch":${cfg.epoch},"requests_total":${req_tot},"tok_per_sec":${tok_per_sec:.3f},"ttft_ms":${ttft_ms:.3f},"draft_acc_rate":${acc_rate:.4f},"gs_hit_rate":${gs_rate:.4f},"active_jobs":${active_j},"xpool_pages":${used_pages},"disk_tier_bytes":${disk_bytes},"gdn_staged_discards":${gdn_discards},"radix_prefix_hits":${radix_hits},"radix_prefix_tokens":${radix_toks},"radix_cached_pages":${radix_pages},"prefix_ram_pages":${sched_m.prefix_ram_pages},"prefix_disk_pages":${sched_m.prefix_disk_pages},"prefix_ram_hits":${sched_m.prefix_ram_hits},"prefix_disk_hits":${sched_m.prefix_disk_hits},"sysmem_kv_mb":${cfg.sysmem_kv_mb},"sysmem_recurrent_mb":${cfg.sysmem_recurrent_mb},"disk_cache_mb":${cfg.disk_cache_mb},"tpl_ff_chunks":${tpl_ff_chunks},"tpl_ff_tokens":${tpl_ff_toks},"dflash_drafts_total":${dflash_drafts},"dflash_trimmed_tokens_total":${dflash_trimmed},"dflash_ctx_kv_appends_total":${dflash_ctx_appends},"dflash_avg_draft_us":${dflash_avg_us:.2f},"wiring_alarms_total":${alarms.len},"wiring_alarms":${alarms_json}}')
	}
	mut sb := strings.new_builder(512)
	sb.write_string('# HELP es_tok_per_sec Decode throughput in tokens per second\n')
	sb.write_string('# TYPE es_tok_per_sec gauge\n')
	sb.write_string('es_tok_per_sec ${tok_per_sec:.3f}\n')
	sb.write_string('# HELP es_ttft_ms Mean time to first token in milliseconds\n')
	sb.write_string('# TYPE es_ttft_ms gauge\n')
	sb.write_string('es_ttft_ms ${ttft_ms:.3f}\n')
	sb.write_string('# HELP es_draft_acc_rate Speculative draft acceptance rate\n')
	sb.write_string('# TYPE es_draft_acc_rate gauge\n')
	sb.write_string('es_draft_acc_rate ${acc_rate:.4f}\n')
	sb.write_string('# HELP es_gs_hit_rate DEPRECATED legacy n-gram aggregate — superseded by es_gs_lookup_hit_rate / es_gs_lookup_hits_total / es_gs_chain_tokens_total (rider truth set); never for new claims.\n')
	sb.write_string('# TYPE es_gs_hit_rate gauge\n')
	sb.write_string('es_gs_hit_rate ${gs_rate:.4f}\n')
	sb.write_string('# HELP es_active_jobs Currently active scheduler jobs\n')
	sb.write_string('# TYPE es_active_jobs gauge\n')
	sb.write_string('es_active_jobs ${active_j}\n')
	sb.write_string('# HELP es_xpool_pages Allocated XPool KV pages\n')
	sb.write_string('# TYPE es_xpool_pages gauge\n')
	sb.write_string('es_xpool_pages ${used_pages}\n')
	sb.write_string('# HELP es_disk_tier_bytes Bytes written to NVMe DiskTier\n')
	sb.write_string('# TYPE es_disk_tier_bytes counter\n')
	sb.write_string('es_disk_tier_bytes ${disk_bytes}\n')
	sb.write_string('# HELP es_gdn_staged_discards Speculative GDN stage discards\n')
	sb.write_string('# TYPE es_gdn_staged_discards counter\n')
	sb.write_string('es_gdn_staged_discards ${gdn_discards}\n')
	sb.write_string('# HELP es_config_epoch Live RuntimeConfig epoch\n')
	sb.write_string('# TYPE es_config_epoch counter\n')
	sb.write_string('es_config_epoch ${cfg.epoch}\n')
	sb.write_string('# HELP es_radix_prefix_hits RadixTree prefix cache hits\n')
	sb.write_string('# TYPE es_radix_prefix_hits counter\n')
	sb.write_string('es_radix_prefix_hits ${radix_hits}\n')
	sb.write_string('# HELP es_radix_prefix_tokens RadixTree prefix cache matched tokens\n')
	sb.write_string('# TYPE es_radix_prefix_tokens counter\n')
	sb.write_string('es_radix_prefix_tokens ${radix_toks}\n')
	sb.write_string('# HELP es_radix_cached_pages RadixTree cached prefix pages\n')
	sb.write_string('# TYPE es_radix_cached_pages gauge\n')
	sb.write_string('es_radix_cached_pages ${radix_pages}\n')
	sb.write_string('# HELP es_tpl_ff_chunks DynamicTemplateController fast-forward chunks emitted\n')
	sb.write_string('# TYPE es_tpl_ff_chunks counter\n')
	sb.write_string('es_tpl_ff_chunks ${tpl_ff_chunks}\n')
	sb.write_string('# HELP es_tpl_ff_tokens DynamicTemplateController fast-forward tokens emitted\n')
	sb.write_string('# TYPE es_tpl_ff_tokens counter\n')
	sb.write_string('es_tpl_ff_tokens ${tpl_ff_toks}\n')
	sb.write_string('# HELP es_dflash_drafts_total DFlash2 speculative draft proposals emitted\n')
	sb.write_string('# TYPE es_dflash_drafts_total counter\n')
	sb.write_string('es_dflash_drafts_total ${dflash_drafts}\n')
	sb.write_string('# HELP es_dflash_trimmed_tokens_total DFlash2 draft tokens trimmed by confidence threshold\n')
	sb.write_string('# TYPE es_dflash_trimmed_tokens_total counter\n')
	sb.write_string('es_dflash_trimmed_tokens_total ${dflash_trimmed}\n')
	sb.write_string('# HELP es_dflash_ctx_kv_appends_total DFlash2 context KV ring token appends\n')
	sb.write_string('# TYPE es_dflash_ctx_kv_appends_total counter\n')
	sb.write_string('es_dflash_ctx_kv_appends_total ${dflash_ctx_appends}\n')
	sb.write_string('# HELP es_dflash_avg_draft_us Mean DFlash2 draft latency in microseconds\n')
	sb.write_string('# TYPE es_dflash_avg_draft_us gauge\n')
	sb.write_string('es_dflash_avg_draft_us ${dflash_avg_us:.2f}\n')
	sb.write_string('# HELP es_wiring_alarms_total Active runtime wiring/liveness alarms across all subsystems\n')
	sb.write_string('# TYPE es_wiring_alarms_total gauge\n')
	sb.write_string('es_wiring_alarms_total ${alarms.len}\n')
	for a in alarms {
		sb.write_string('es_wiring_alarm{subsystem="${a.subsystem}",code="${a.code}",severity="${a.severity}"} 1\n')
	}
	sb.write_string('es_sysmem_kv_mb ${cfg.sysmem_kv_mb}\n')
	sb.write_string('es_sysmem_recurrent_mb ${cfg.sysmem_recurrent_mb}\n')
	sb.write_string('es_disk_cache_mb ${cfg.disk_cache_mb}\n')
	if h.lane_admission != unsafe { nil } {
		if lane_st := h.lane_admission.lane_snapshot('inference') {
			sb.write_string('# HELP es_lane_admission_in_flight Current in-flight items on the inference admission lane\n')
			sb.write_string('# TYPE es_lane_admission_in_flight gauge\n')
			sb.write_string('es_lane_admission_in_flight ${lane_st.in_flight_items}\n')
			sb.write_string('# HELP es_lane_admission_admitted_total Total admitted requests on the inference lane\n')
			sb.write_string('# TYPE es_lane_admission_admitted_total counter\n')
			sb.write_string('es_lane_admission_admitted_total ${lane_st.admitted_count}\n')
			sb.write_string('# HELP es_lane_admission_shadow_shed_total Total shadow-shed requests on the inference lane\n')
			sb.write_string('# TYPE es_lane_admission_shadow_shed_total counter\n')
			sb.write_string('es_lane_admission_shadow_shed_total ${lane_st.shadow_shed_count}\n')
		}
	}
	sb.write_string('# BEGIN scheduler-global totals (export_prometheus)\n')
	sb.write_string(rider_txt)
	sb.write_string('# END scheduler-global totals\n')
	mut p3_st := p3_compat_state()
	sb.write_string(p3_st.render_vllm_prometheus_histograms())
	return text_resp(.ok, 'text/plain; version=0.0.4; charset=utf-8', sb.str())
}

fn validate_request_path(raw_path string) ! {
	if raw_path.len == 0 {
		return error('empty request path')
	}
	if raw_path == '*' {
		return
	}
	if raw_path[0] != `/` {
		return error('request path must start with /')
	}
	mut decoded := []u8{cap: raw_path.len}
	mut i := 0
	for i < raw_path.len {
		ch := raw_path[i]
		if ch == 0 || ch == `\\` {
			return error('invalid character in request path')
		}
		if ch == `%` {
			if i + 2 >= raw_path.len {
				return error('malformed percent-encoding in request path')
			}
			hi := hex_digit_val(raw_path[i + 1])
			lo := hex_digit_val(raw_path[i + 2])
			if hi < 0 || lo < 0 {
				return error('malformed percent-encoding in request path')
			}
			b := u8((hi << 4) | lo)
			if b == 0 {
				return error('null byte in request path')
			}
			if b == `/` || b == `\\` {
				return error('encoded path separator in request path')
			}
			decoded << b
			i += 3
			continue
		}
		decoded << ch
		i++
	}
	dec_str := decoded.bytestr()
	for seg in dec_str.split('/') {
		if seg == '.' || seg == '..' {
			return error('path traversal segment not allowed in request path')
		}
	}
}

fn extract_presented_api_key(req http.Request) string {
	if xkey := req.header.get_custom('X-API-Key') {
		t := xkey.trim_space()
		if t.len > 0 {
			return t
		}
	}
	if xkey_lo := req.header.get_custom('x-api-key') {
		t := xkey_lo.trim_space()
		if t.len > 0 {
			return t
		}
	}
	if auth := req.header.get(.authorization) {
		if auth.len > 7 && auth[..7].to_lower() == 'bearer ' {
			return auth[7..].trim_space()
		}
	}
	return ''
}

// check_scoped_auth enforces opt-in scoped API keys (read / inference / admin) when
// Handler.scoped_auth is configured. Has zero impact when scoped_auth is empty.
fn (mut h Handler) check_scoped_auth(req http.Request, path string) (bool, http.Status, string) {
	if !h.scoped_auth.is_configured() {
		if h.check_auth(req, path) {
			return true, .ok, ''
		}
		return false, .unauthorized, 'unauthorized'
	}
	norm_path := if path.len > 1 { path.trim_right('/') } else { path }
	if req.method == .options || norm_path == '/health' || norm_path == '/ping'
		|| norm_path == '/ready' || norm_path == '/health/ready' {
		return true, .ok, ''
	}
	if req.method == .get && (norm_path == '/admin' || norm_path == '/admin/app.js') {
		return true, .ok, ''
	}
	presented := extract_presented_api_key(req)
	if presented.len == 0 {
		return false, .unauthorized, 'unauthorized'
	}
	master_key := h.active_api_key()
	if master_key.len > 0 && constant_time_eq(presented, master_key) {
		return true, .ok, ''
	}
	req_scope := substrate.required_scope_for_route(req.method.str(), norm_path)
	recognized, allowed := h.scoped_auth.authorize_status(presented, req_scope)
	if !recognized {
		return false, .unauthorized, 'unauthorized'
	}
	if !allowed {
		return false, .forbidden, 'insufficient_scope'
	}
	return true, .ok, ''
}

pub fn (mut h Handler) handle(req http.Request) http.Response {
	raw_path := req.url.all_before('?')
	validate_request_path(raw_path) or {
		return err_resp(.bad_request, err.msg(), 'invalid_request_path')
	}
	path := if raw_path.len > 1 { raw_path.trim_right('/') } else { raw_path }
	if req.method == .options {
		return cors_preflight_resp_for_req(req, path)
	}
	query := parse_query_params(req.url)
	if !h.check_loopback_dns_rebinding(req, path) {
		return apply_cors_for_req(err_resp(.forbidden, 'Forbidden: non-loopback Host/Origin on loopback-bound endpoint', 'dns_rebinding_blocked'), req, path)
	}
	if path != '/health' && !rate_limit_allow_client(request_client_key(req, 'local')) {
		return apply_cors_for_req(err_resp(.too_many_requests, 'Rate limit exceeded', 'rate_limit_exceeded'), req, path)
	}
	auth_ok, auth_status, auth_code := h.check_scoped_auth(req, path)
	if !auth_ok {
		auth_msg := if auth_status == .forbidden { 'Forbidden: insufficient API key scope' } else { 'Unauthorized' }
		return apply_cors_for_req(err_resp(auth_status, auth_msg, auth_code), req, path)
	}
	mut acquired_tenant_key := ''
	if h.tenant_quotas.tenants.len > 0 && path != '/health' && path != '/ping'
		&& path != '/ready' && path != '/health/ready' {
		presented := extract_presented_api_key(req)
		if presented.len > 0 {
			dec := h.tenant_quotas.authenticate_and_acquire_at(presented, '', i64(time.sys_mono_now()))
			if !dec.allowed {
				return apply_cors_for_req(err_resp(dec.status, 'Tenant quota or authentication rejected', dec.error_code), req, path)
			}
			acquired_tenant_key = presented
		}
	}
	defer {
		if acquired_tenant_key.len > 0 {
			h.tenant_quotas.release_slot(acquired_tenant_key)
		}
	}
	mut lane_res := LaneAdmissionReservation{
		released: true
	}
	if h.lane_admission != unsafe { nil }
		&& path in ['/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages', '/v1/decisions'] {
		if res := h.lane_admission.admit('inference', 1) {
			lane_res = res
			if lane_res.outcome == .shed_enforced {
				return apply_cors_for_req(err_resp(.too_many_requests, 'Inference lane overloaded', 'lane_admission_shed'), req, path)
			}
		}
	}
	defer {
		if h.lane_admission != unsafe { nil } && !lane_res.released {
			h.lane_admission.release(mut lane_res)
		}
	}
	mut p3_st := p3_compat_state()
	if sup_resp := p3_st.check_supervisor_inference_gate(path) {
		p3_st.record_live_request(req.method.str(), path, sup_resp.status_code, 0.0)
		return apply_cors_for_req(sup_resp, req, path)
	}
	t0 := time.sys_mono_now()
	resp := apply_cors_for_req(h.handle_route(req, path, query), req, path)
	elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
	p3_st.record_live_request(req.method.str(), path, resp.status_code, elapsed_ms)
	return resp
}

fn is_loopback_host(host_raw string) bool {
	mut h := host_raw.trim_space().to_lower()
	if h.len == 0 {
		return true
	}
	if h.starts_with('http://') {
		h = h[7..]
	} else if h.starts_with('https://') {
		h = h[8..]
	}
	if slash := h.index('/') {
		h = h[..slash]
	}
	if h.starts_with('[') {
		if rb := h.index(']') {
			h = h[1..rb]
		}
	} else if colon := h.index(':') {
		h = h[..colon]
	}
	return h == 'localhost' || h == '127.0.0.1' || h == '::1' || h.ends_with('.localhost')
}

fn (h &Handler) check_loopback_dns_rebinding(req http.Request, _path string) bool {
	bind_host := h.opts.host.trim_space().to_lower()
	is_loopback_bind := bind_host == '127.0.0.1' || bind_host == 'localhost' || bind_host == '::1'
	if !is_loopback_bind {
		return true
	}
	if host_hdr := req.header.get(.host) {
		if !is_loopback_host(host_hdr) {
			return false
		}
	}
	if orig_hdr := req.header.get(.origin) {
		if !is_loopback_host(orig_hdr) {
			return false
		}
	}
	return true
}

fn (mut h Handler) handle_telemetry(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required on /v1/telemetry', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	h.metrics.mu.@lock()
	active := h.metrics.active_jobs
	reqs := h.metrics.requests_total
	prompt_tot := h.metrics.prompt_tokens_total
	comp_tot := h.metrics.completion_tokens_total
	last_dec_tps := h.metrics.last_decode_tps
	last_pre_tps := h.metrics.last_prefill_tps
	last_ttft := h.metrics.last_ttft_ms
	recent := h.recent_reqs.clone()
	h.metrics.mu.unlock()

	mut sm := h.sched.metrics()
	mut disk_bytes := u64(0)
	mut used_pages := 0
	mut total_pages := 0
	mut ram_pages := 0
	mut disk_pages := 0
	mut active_slots_json := []string{}
	mut sched_ref := h.sched
	mut pt_ref := h.pt
	mut disk_ref := h.disk
	mut sm_ptr := &sm
	mut db_ptr := &disk_bytes
	mut up_ptr := &used_pages
	mut tp_ptr := &total_pages
	mut rp_ptr := &ram_pages
	mut dp_ptr := &disk_pages
	mut slots_ptr := &active_slots_json
	h.run_serialized(fn [mut sched_ref, mut pt_ref, mut disk_ref, mut sm_ptr, mut db_ptr, mut up_ptr, mut tp_ptr, mut rp_ptr, mut dp_ptr, mut slots_ptr] () {
		mut up := 0
		for p in pt_ref.pages {
			if p.state != .free_page {
				up++
			}
		}
		mut s_arr := []string{cap: sched_ref.jobs.len}
		for j in sched_ref.jobs {
			phase := if j.prompt_left > 0 {
				'prefill'
			} else if j.is_generating {
				'decode'
			} else {
				'active'
			}
			s_arr << '{"job_id":${j.id},"id":${j.id},"phase":${jstr(phase)},"state":${jstr(phase)},"seq_len":${j.seq_len},"prompt_left":${j.prompt_left},"generated_tokens":${j.generated_tokens},"gdn_slot":${j.gdn_slot},"pages":${j.page_ids.len}}'
		}
		unsafe {
			*sm_ptr = sched_ref.metrics()
			*db_ptr = if disk_ref != unsafe { nil } { disk_ref.stats().used_bytes } else { u64(0) }
			*up_ptr = up
			*tp_ptr = pt_ref.pages.len
			*rp_ptr = pt_ref.ram_pages.len
			*dp_ptr = pt_ref.disk_prefix_pages_count()
			*slots_ptr = s_arr
		}
	})
	nvml_s := if h.nvml_probe != unsafe { nil } { h.nvml_probe.sample() } else { substrate.NvmlSample{} }
	ecu_act := if h.ecu != unsafe { nil } {
		h.ecu.mode = substrate.parse_power_mode(cfg.power_mode)
		h.ecu.evaluate(nvml_s.temp_c, active, false)
	} else {
		substrate.EcuAction{ reason: 'unavailable' }
	}
	mut recent_sb := strings.new_builder(256)
	recent_sb.write_u8(`[`)
	for i, r in recent {
		if i > 0 {
			recent_sb.write_u8(`,`)
		}
		recent_sb.write_string('{"timestamp_ms":${r.timestamp_ms},"prompt_tokens":${r.prompt_tokens},"completion_tokens":${r.completion_tokens},"ttft_ms":${r.ttft_ms:.3f},"decode_tps":${r.decode_tps:.3f},"finish_reason":${jstr(r.finish_reason)}}')
	}
	recent_sb.write_u8(`]`)
	shm_payload := '{"served_name":${jstr(cfg.served_name)},"active_jobs":${active},"requests_total":${reqs},"last_decode_tps":${last_dec_tps:.2f},"vram_used_pages":${used_pages},"ram_pages":${ram_pages},"disk_pages":${disk_pages}}'
	shm_path := substrate.write_shm_telemetry(cfg.port, shm_payload) or { '' }
	body := '{"served_name":${jstr(cfg.served_name)},"epoch":${cfg.epoch},"active_slots":[${active_slots_json.join(',')}],"active_slot_count":${active_slots_json.len},"active_jobs":${active},"requests_total":${reqs},"prompt_tokens_total":${prompt_tot},"completion_tokens_total":${comp_tot},"last_decode_tps":${last_dec_tps:.3f},"last_prefill_tps":${last_pre_tps:.3f},"last_ttft_ms":${last_ttft:.3f},"kv_tiers":{"vram_pages_used":${used_pages},"vram_pages_total":${total_pages},"ram_pages":${ram_pages},"disk_pages":${disk_pages},"disk_tier_bytes":${disk_bytes},"radix_prefix_hits":${sm.radix_prefix_hits},"prefix_ram_hits":${sm.prefix_ram_hits},"prefix_disk_hits":${sm.prefix_disk_hits}},"nvml":${nvml_s.to_json()},"ecu":{"mode":${jstr(cfg.power_mode)},"throttle_level":${ecu_act.throttle_level},"target_max_batch":${ecu_act.target_max_batch},"chunk_size_scale":${ecu_act.chunk_size_scale:.2f},"reason":${jstr(ecu_act.reason)}},"shm_path":${jstr(shm_path)},"recent_requests":${recent_sb.str()}}'
	return json_resp(.ok, body)
}

fn (mut h Handler) handle_prewarm(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/prewarm', 'method_not_allowed')
	}
	req_map := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut prompt := (req_map['prompt'] or { json2.Any('') }).str()
	if prompt.len == 0 && 'messages' in req_map {
		msgs := parse_messages(req_map)
		tools := cognition.canonicalize_tools(parse_tools(req_map))
		enable_think := (req_map['enable_thinking'] or { json2.Any(false) }).bool()
		prompt = tokenizer.render_chat_prompt(msgs, tools, enable_think, false, '')
	}
	if prompt.len == 0 {
		return err_resp(.bad_request, 'prompt or messages is required on /v1/prewarm', 'missing_prompt')
	}
	toks := h.encode_prompt(prompt)
	mut prefilled := false
	if h.opts.model != unsafe { nil } || h.opts.forward_fn != none {
		params := cognition.normalize_sampler_params(cognition.SamplerParams{
			temperature: 0.0
			max_tokens:  1
		})
		loop_dec := cognition.LoopDecision{
			enable_thinking: false
			passes:          1
		}
		_, _, _, _, _, fin, _ := h.run_scheduled_request_opts(prompt, params, loop_dec, false, '', '',
			RequestForwardExtras{})
		if fin == 'overloaded' {
			return err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
		}
		prefilled = true
	}
	return json_resp(.ok, '{"ok":true,"tokens":${toks.len},"prefilled":${prefilled}}')
}

fn encode_page_meta_bytes(phash u64, seq_id int, tok_count int) []u8 {
	mut out := []u8{len: 16}
	for i := 0; i < 8; i++ {
		out[i] = u8((phash >> u64(i * 8)) & 0xff)
	}
	s_u := u32(seq_id)
	t_u := u32(tok_count)
	for i := 0; i < 4; i++ {
		out[8 + i] = u8((s_u >> u32(i * 8)) & 0xff)
		out[12 + i] = u8((t_u >> u32(i * 8)) & 0xff)
	}
	return out
}

fn (mut h Handler) handle_sleep(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /sleep', 'method_not_allowed')
	}
	if h.guest_guard == unsafe { nil } {
		return err_resp(.internal_server_error, 'GuestModeGuard not initialized', 'guest_mode_unavailable')
	}
	mut spilled_pages := 0
	mut spilled_bytes := u64(0)
	mut used_gpu_spill := false
	mut gg := h.guest_guard
	mut pt_ref := h.pt
	mut mdl_ref := h.opts.model
	mut sp_ptr := &spilled_pages
	mut sb_ptr := &spilled_bytes
	mut gpu_ptr := &used_gpu_spill
	h.run_serialized(fn [mut gg, mut pt_ref, mut mdl_ref, mut sp_ptr, mut sb_ptr, mut gpu_ptr] () {
		gg.active = true
		has_gpu_kv := mdl_ref != unsafe { nil } && mdl_ref.kv_bufs.k_nvfp4 != unsafe { nil }
		mut k_b := u64(0)
		if has_gpu_kv {
			_, kb, _, _, _, _, _ := mdl_ref.kv_page_byte_layout()
			k_b = kb
		}
		for pid, p in pt_ref.pages {
			if p.state == .free_page {
				continue
			}
			if has_gpu_kv && k_b > 0 && u64(pid + 1) * k_b <= mdl_ref.kv_bufs.layer_k_stride {
				if gg.can_spill(k_b) {
					dev_ptr := unsafe { voidptr(u64(mdl_ref.kv_bufs.k_nvfp4) + u64(pid) * k_b) }
					gg.spill_device_page(pid, dev_ptr, k_b, mdl_ref.streams.compute) or { break }
					unsafe {
						*gpu_ptr = true
					}
				}
			} else {
				payload := if p.data.len > 0 {
					p.data
				} else {
					encode_page_meta_bytes(p.phash, p.seq_id, p.tok_count)
				}
				if gg.can_spill(u64(payload.len)) {
					gg.spill_page(pid, payload) or { break }
				}
			}
		}
		unsafe {
			*sp_ptr = gg.spilled_page_count()
			*sb_ptr = gg.spilled_bytes
		}
	})
	return json_resp(.ok, '{"ok":true,"sleeping":true,"spilled_pages":${spilled_pages},"spilled_bytes":${spilled_bytes},"gpu_spill":${used_gpu_spill}}')
}

fn (mut h Handler) handle_wake(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /wake', 'method_not_allowed')
	}
	if h.guest_guard == unsafe { nil } {
		return err_resp(.internal_server_error, 'GuestModeGuard not initialized', 'guest_mode_unavailable')
	}
	mut restored_pages := 0
	mut used_gpu_restore := false
	mut gg := h.guest_guard
	mut pt_ref := h.pt
	mut mdl_ref := h.opts.model
	mut rp_ptr := &restored_pages
	mut gpu_ptr := &used_gpu_restore
	h.run_serialized(fn [mut gg, mut pt_ref, mut mdl_ref, mut rp_ptr, mut gpu_ptr] () {
		mut restored_cnt := 0
		has_gpu_kv := mdl_ref != unsafe { nil } && mdl_ref.kv_bufs.k_nvfp4 != unsafe { nil }
		if has_gpu_kv {
			_, k_b, _, _, _, _, _ := mdl_ref.kv_page_byte_layout()
			mut pids := []int{cap: gg.slices.len}
			for s in gg.slices {
				pids << s.page_id
			}
			for pid in pids {
				if k_b > 0 && pid >= 0 && u64(pid + 1) * k_b <= mdl_ref.kv_bufs.layer_k_stride {
					dev_ptr := unsafe { voidptr(u64(mdl_ref.kv_bufs.k_nvfp4) + u64(pid) * k_b) }
					if ok := gg.restore_device_page(pid, dev_ptr, mdl_ref.streams.compute) {
						if ok {
							restored_cnt++
							unsafe {
								*gpu_ptr = true
							}
						}
					}
				}
			}
		}
		rem := gg.restore_all()
		for pid, buf in rem {
			if pid >= 0 && pid < pt_ref.pages.len && pt_ref.pages[pid].data.len == 0 && buf.len > 0 {
				pt_ref.pages[pid].data = buf.clone()
			}
		}
		restored_cnt += rem.len
		unsafe {
			*rp_ptr = restored_cnt
		}
	})
	return json_resp(.ok, '{"ok":true,"sleeping":false,"restored_pages":${restored_pages},"gpu_restore":${used_gpu_restore}}')
}

fn (mut h Handler) handle_cache_memory(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required on /v1/cache/memory', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	mut used_pages := 0
	mut total_pages := 0
	mut ram_pages := 0
	mut disk_pages := 0
	mut disk_bytes := u64(0)
	mut sm := h.sched.metrics()
	mut pt_ref := h.pt
	mut disk_ref := h.disk
	mut sched_ref := h.sched
	mut up_ptr := &used_pages
	mut tp_ptr := &total_pages
	mut rp_ptr := &ram_pages
	mut dp_ptr := &disk_pages
	mut db_ptr := &disk_bytes
	mut sm_ptr := &sm
	h.run_serialized(fn [mut pt_ref, mut disk_ref, mut sched_ref, mut up_ptr, mut tp_ptr, mut rp_ptr, mut dp_ptr, mut db_ptr, mut sm_ptr] () {
		mut up := 0
		for p in pt_ref.pages {
			if p.state != .free_page {
				up++
			}
		}
		unsafe {
			*up_ptr = up
			*tp_ptr = pt_ref.pages.len
			*rp_ptr = pt_ref.ram_pages.len
			*dp_ptr = pt_ref.disk_prefix_pages_count()
			*db_ptr = if disk_ref != unsafe { nil } { disk_ref.stats().used_bytes } else { u64(0) }
			*sm_ptr = sched_ref.metrics()
		}
	})
	return json_resp(.ok, '{"vram_pages_used":${used_pages},"vram_pages_total":${total_pages},"ram_pages":${ram_pages},"ram_budget_mb":${cfg.sysmem_kv_mb},"disk_pages":${disk_pages},"disk_used_bytes":${disk_bytes},"disk_cache_mb":${cfg.disk_cache_mb},"radix_prefix_hits":${sm.radix_prefix_hits},"prefix_ram_hits":${sm.prefix_ram_hits},"prefix_disk_hits":${sm.prefix_disk_hits},"namespace_hash":"${h.namespace_hash:016x}"}')
}

fn (mut h Handler) handle_replica_identity(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required on /v1/replica/identity', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	arch := if h.opts.model != unsafe { nil } && h.opts.model.manifest.cfg.arch.len > 0 {
		h.opts.model.manifest.cfg.arch
	} else {
		'qwen4_exp'
	}
	return json_resp(.ok, '{"served_name":${jstr(cfg.served_name)},"model_dir":${jstr(cfg.model_dir)},"namespace_hash":"${h.namespace_hash:016x}","kv_codec":${jstr(cfg.kv_codec)},"cache_mode":${jstr(h.opts.cache_mode)},"arch":${jstr(arch)},"version":"1.0.0"}')
}

fn sanitize_slot_filename(raw string, sid int) !string {
	t := raw.trim_space()
	if t.len == 0 {
		return 'slot_${sid}.json'
	}
	if t.contains('/') || t.contains('\\') || t.contains('..') || t.contains('\0') {
		return error('invalid slot filename: path separators and traversal are not allowed')
	}
	return t
}

fn (h &Handler) slot_save_dir() string {
	if h.disk != unsafe { nil } && h.disk.dir.len > 0 {
		return os.join_path(h.disk.dir, 'slots')
	}
	return os.join_path(os.temp_dir(), 'esv_slots')
}

fn (mut h Handler) handle_slots_list(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required on /slots', 'method_not_allowed')
	}
	mut slots_json := []string{}
	mut sched_ref := h.sched
	mut slots_ptr := &slots_json
	h.run_serialized(fn [mut sched_ref, mut slots_ptr] () {
		mut items := []string{cap: sched_ref.jobs.len}
		for idx, j in sched_ref.jobs {
			phase := if j.prompt_left > 0 {
				'prefill'
			} else if j.is_generating {
				'decode'
			} else {
				'active'
			}
			items << '{"slot_id":${idx},"job_id":${j.id},"phase":${jstr(phase)},"seq_len":${j.seq_len},"prompt_left":${j.prompt_left},"generated_tokens":${j.generated_tokens},"gdn_slot":${j.gdn_slot},"page_count":${j.page_ids.len},"snapshot_id":${j.snapshot_id}}'
		}
		unsafe {
			*slots_ptr = items
		}
	})
	h.mu.@lock()
	mut saved_ids := h.slot_saves.keys()
	saved_ids.sort()
	mut saved_json := []string{cap: saved_ids.len}
	for sid in saved_ids {
		meta := h.slot_saves[sid] or { '' }
		parts := meta.split('|')
		snap_id := if parts.len > 0 { parts[0].int() } else { 0 }
		fname := if parts.len > 1 { parts[1] } else { meta }
		saved_json << '{"slot_id":${sid},"snapshot_id":${snap_id},"filename":${jstr(fname)}}'
	}
	h.mu.unlock()
	return json_resp(.ok, '{"slots":[${slots_json.join(',')}],"active_count":${slots_json.len},"saved_slots":[${saved_json.join(',')}]}')
}

fn (mut h Handler) handle_slots_action(req http.Request, slot_id_str string, query map[string]string) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /slots/:id', 'method_not_allowed')
	}
	sid := slot_id_str.trim_space().int()
	if sid < 0 || (sid == 0 && slot_id_str.trim_space() != '0') {
		return err_resp(.bad_request, 'Invalid slot id: ${slot_id_str}', 'invalid_slot_id')
	}
	action := (query['action'] or { '' }).trim_space().to_lower()
	if action !in ['save', 'restore', 'erase'] {
		return err_resp(.bad_request, 'action query parameter must be save, restore, or erase', 'invalid_action')
	}
	mut req_filename := ''
	if req.data.trim_space().len > 0 {
		if m := decode_json_object(req.data) {
			req_filename = (m['filename'] or { json2.Any('') }).str()
		}
	}
	safe_fname := sanitize_slot_filename(req_filename, sid) or {
		return err_resp(.bad_request, err.msg(), 'invalid_filename')
	}
	save_dir := h.slot_save_dir()

	match action {
		'save' {
			mut snap_id := 0
			mut num_toks := 0
			mut gdn_slot := -1
			mut page_hashes := []string{}
			mut disk_persisted := 0
			mut sched_ref := h.sched
			mut pt_ref := h.pt
			mut disk_ref := h.disk
			mut snap_ptr := &snap_id
			mut toks_ptr := &num_toks
			mut gdn_ptr := &gdn_slot
			mut hashes_ptr := &page_hashes
			mut dp_ptr := &disk_persisted
			h.run_serialized(fn [mut sched_ref, mut pt_ref, mut disk_ref, sid, mut snap_ptr, mut toks_ptr, mut gdn_ptr, mut hashes_ptr, mut dp_ptr] () {
				mut page_ids := []int{}
				mut nt := 0
				mut gs := -1
				for idx, j in sched_ref.jobs {
					if j.id == sid || idx == sid {
						page_ids = j.page_ids.clone()
						nt = j.seq_len
						gs = j.gdn_slot
						break
					}
				}
				if page_ids.len == 0 {
					if pids := pt_ref.seq_pages[sid] {
						page_ids = pids.clone()
						nt = pt_ref.seq_lens[sid] or { 0 }
					} else {
						for pid, p in pt_ref.pages {
							if p.state != .free_page && p.seq_id == sid {
								page_ids << pid
								nt += p.tok_count
							}
						}
					}
				}
				sn_id := pt_ref.create_snapshot(page_ids, nt, gs)
				mut hashes := []string{cap: page_ids.len}
				mut d_cnt := 0
				for pid in page_ids {
					if pid >= 0 && pid < pt_ref.pages.len {
						p := pt_ref.pages[pid]
						hashes << '${p.phash:016x}'
						if disk_ref != unsafe { nil } && p.phash != 0 {
							payload := if p.data.len > 0 {
								p.data
							} else {
								encode_page_meta_bytes(p.phash, p.seq_id, p.tok_count)
							}
							if _ := disk_ref.put_page(p.phash, payload) {
								d_cnt++
							}
						}
					}
				}
				unsafe {
					*snap_ptr = sn_id
					*toks_ptr = nt
					*gdn_ptr = gs
					*hashes_ptr = hashes
					*dp_ptr = d_cnt
				}
			})
			mut hashes_json := []string{cap: page_hashes.len}
			for hs in page_hashes {
				hashes_json << jstr(hs)
			}
			manifest := '{"slot_id":${sid},"snapshot_id":${snap_id},"filename":${jstr(safe_fname)},"num_toks":${num_toks},"gdn_slot":${gdn_slot},"page_count":${page_hashes.len},"page_hashes":[${hashes_json.join(',')}]}'
			os.mkdir_all(save_dir) or {}
			os.write_file(os.join_path(save_dir, safe_fname), manifest) or {}
			h.mu.@lock()
			h.slot_saves[sid] = '${snap_id}|${safe_fname}|${num_toks}|${gdn_slot}|${page_hashes.len}|${page_hashes.join(',')}'
			h.mu.unlock()
			return json_resp(.ok, '{"ok":true,"slot_id":${sid},"action":"save","snapshot_id":${snap_id},"filename":${jstr(safe_fname)},"num_toks":${num_toks},"gdn_slot":${gdn_slot},"page_count":${page_hashes.len},"disk_persisted":${disk_persisted},"page_hashes":[${hashes_json.join(',')}]}')
		}
		'restore' {
			h.mu.@lock()
			saved_meta := h.slot_saves[sid] or { '' }
			h.mu.unlock()
			mut snap_id := 0
			mut fname := safe_fname
			mut num_toks := 0
			mut gdn_slot := -1
			mut page_count := 0
			mut found := false
			if saved_meta.len > 0 {
				found = true
				parts := saved_meta.split('|')
				snap_id = if parts.len > 0 { parts[0].int() } else { 0 }
				if parts.len > 1 && parts[1].len > 0 {
					fname = parts[1]
				}
				if parts.len > 2 {
					num_toks = parts[2].int()
				}
				if parts.len > 3 {
					gdn_slot = parts[3].int()
				}
				if parts.len > 4 {
					page_count = parts[4].int()
				}
			} else if req_filename.len > 0 {
				mpath := os.join_path(save_dir, safe_fname)
				if raw_m := os.read_file(mpath) {
					if mm := decode_json_object(raw_m) {
						found = true
						snap_id = (mm['snapshot_id'] or { json2.Any(0) }).int()
						num_toks = (mm['num_toks'] or { json2.Any(0) }).int()
						gdn_slot = (mm['gdn_slot'] or { json2.Any(-1) }).int()
						page_count = (mm['page_count'] or { json2.Any(0) }).int()
						h.mu.@lock()
						h.slot_saves[sid] = '${snap_id}|${safe_fname}|${num_toks}|${gdn_slot}|${page_count}|'
						h.mu.unlock()
					}
				}
			}
			if !found {
				return err_resp(.not_found, 'No saved state for slot ${sid}', 'slot_state_not_found')
			}
			mut attached_pages := 0
			mut pt_ref := h.pt
			mut ap_ptr := &attached_pages
			h.run_serialized(fn [mut pt_ref, snap_id, mut ap_ptr] () {
				if snap_id > 0 {
					if pids := pt_ref.attach_snapshot(snap_id) {
						unsafe {
							*ap_ptr = pids.len
						}
					}
				}
			})
			return json_resp(.ok, '{"ok":true,"slot_id":${sid},"action":"restore","snapshot_id":${snap_id},"filename":${jstr(fname)},"num_toks":${num_toks},"gdn_slot":${gdn_slot},"page_count":${page_count},"attached_pages":${attached_pages}}')
		}
		'erase' {
			h.mu.@lock()
			saved_meta := h.slot_saves[sid] or { '' }
			h.slot_saves.delete(sid)
			h.mu.unlock()
			mut snap_id := 0
			mut fname := ''
			if saved_meta.len > 0 {
				parts := saved_meta.split('|')
				snap_id = if parts.len > 0 { parts[0].int() } else { 0 }
				if parts.len > 1 {
					fname = parts[1]
				}
			}
			if snap_id > 0 {
				mut pt_ref := h.pt
				h.run_serialized(fn [mut pt_ref, snap_id] () {
					if snap_id in pt_ref.snapshots {
						pt_ref.release_snapshot(snap_id)
					}
				})
			}
			if fname.len > 0 {
				os.rm(os.join_path(save_dir, fname)) or {}
			}
			return json_resp(.ok, '{"ok":true,"slot_id":${sid},"action":"erase","snapshot_id":${snap_id},"filename":"erased"}')
		}
		else {
			return err_resp(.bad_request, 'action query parameter must be save, restore, or erase', 'invalid_action')
		}
	}
}

fn (mut h Handler) handle_route(req http.Request, path string, query map[string]string) http.Response {
	match path {
		'/ping' {
			return h.handle_ping(req)
		}
		'/ready', '/health/ready' {
			return h.handle_health_readiness(req)
		}
		'/v1/consensus/select' {
			return h.handle_consensus_select(req)
		}
		'/health' {
			if h.active_api_key().len > 0 && !h.has_valid_api_key(req) {
				return json_resp(.ok, '{"status":"ok"}')
			}
			cfg := h.cfg_store.snapshot()
			h.metrics.mu.@lock()
			active := h.metrics.active_jobs
			h_req_tot := h.metrics.requests_total
			h_hook_acc := h.metrics.hook_accepted_draft
			h_hook_prop := h.metrics.hook_proposed_draft
			h_df_drafts := h.metrics.dflash_drafts_total
			h_df_ctx := h.metrics.dflash_ctx_kv_appends_total
			h.metrics.mu.unlock()
			h_sched_m := h.sched.metrics()
			h_alarms := h.collect_wiring_alarms(cfg, h_sched_m, h_req_tot,
				h_hook_acc + h_sched_m.acc_a, h_hook_prop + h_sched_m.acc_w, h_df_drafts,
				h_df_ctx, h.sched.recovery.is_eager_fallback())
			has_vision := h.opts.model != unsafe { nil } && h.opts.model.has_vision_encoder()
			mut caps := ['"chat_completions"', '"completions"', '"responses"', '"anthropic_messages"',
				'"streaming_sse"', '"prompt_progress"', '"prompt_logprobs"', '"timings"',
				'"tool_calling"', '"structured_outputs"', '"ollama_discovery"', '"loopcd_override"']
			if has_vision {
				caps << '"vision"'
			}
			return json_resp(.ok, '{"status":"ok","served_name":${jstr(cfg.served_name)},"epoch":${cfg.epoch},"active_jobs":${active},"sched_owner":"${h.owner_mode.mode_str()}","wiring_alarms_total":${h_alarms.len},"wiring_alarms":${wiring_alarms_json(h_alarms)},"capabilities":[${caps.join(',')}]}')
		}
		'/' {
			return h.handle_ollama_root(req)
		}
		'/api/version' {
			return h.handle_ollama_version(req)
		}
		'/api/status' {
			return h.handle_ollama_status(req)
		}
		'/api/tags' {
			return h.handle_ollama_tags(req)
		}
		'/api/ps' {
			return h.handle_ollama_ps(req)
		}
		'/api/show' {
			return h.handle_ollama_show(req)
		}
		'/v1/model' {
			cfg := h.cfg_store.snapshot()
			return json_resp(.ok, '{"id":${jstr(cfg.served_name)},"object":"model","owned_by":"engine-synthesis","parameters":{"max_seq_len":${cfg.max_seq_len},"max_batch_size":${cfg.max_batch_size},"vram_reserve_gib":${cfg.vram_reserve_gib:.2f},"cache_mode":${jstr(h.opts.cache_mode)},"page_size":${cfg.page_size},"chunk_size":${cfg.chunk_size},"draft_tokens":${cfg.draft_tokens},"hybrid_tokens":${cfg.hybrid_tokens},"loop_passes":${cfg.loop_passes},"sealkv_enabled":${cfg.sealkv_enabled},"xpool_reclaim":${cfg.xpool_reclaim},"cow_snapshots":${cfg.cow_snapshots},"gdn_staged":${cfg.gdn_staged}}}')
		}
		'/v1/models' {
			cfg := h.cfg_store.snapshot()
			created := time.now().unix()
			has_vision := h.opts.model != unsafe { nil } && h.opts.model.has_vision_encoder()
			s1_models := system_one_models_catalog_json_with_vision(cfg, has_vision)
			return json_resp(.ok, '{"object":"list","data":[{"id":${jstr(cfg.served_name)},"object":"model","created":${created},"owned_by":"engine-synthesis","max_model_len":${cfg.max_seq_len},"parameters":{"max_seq_len":${cfg.max_seq_len},"max_batch_size":${cfg.max_batch_size},"cache_mode":${jstr(h.opts.cache_mode)},"loop_passes":${cfg.loop_passes},"draft_tokens":${cfg.draft_tokens},"hybrid_tokens":${cfg.hybrid_tokens}}}],"models":${s1_models}}')
		}
		'/v1/chat/completions' {
			return h.handle_chat_completions(req)
		}
		'/v1/completions' {
			return h.handle_completions(req)
		}
		'/v1/responses' {
			return h.handle_responses(req)
		}
		'/v1/responses/input_tokens' {
			return h.handle_responses_input_tokens(req)
		}
		'/v1/responses/compact' {
			return h.handle_responses_compact(req)
		}
		'/v1/messages', '/v1/v1/messages' {
			return h.handle_anthropic_messages(req)
		}
		'/v1/messages/count_tokens', '/v1/v1/messages/count_tokens' {
			return h.handle_anthropic_count_tokens(req)
		}
		'/v1/embeddings' {
			return h.handle_embeddings(req)
		}
		'/v1/rerank' {
			return h.handle_rerank(req)
		}
		'/v1/systemone', '/evaluate' {
			return h.handle_system_one(req)
		}
		'/api/system-one/config' {
			return h.handle_system_one_config(req)
		}
		'/v1/decisions' {
			return h.handle_openai_decisions(req)
		}
		'/tokenize', '/v1/tokenize' {
			return h.handle_tokenize(req)
		}
		'/detokenize', '/v1/detokenize' {
			return h.handle_detokenize(req)
		}
		'/apply-template', '/v1/apply-template' {
			return h.handle_apply_template(req)
		}
		'/props', '/v1/status' {
			return h.handle_props_status(req)
		}
		'/v1/snapshots' {
			return h.handle_snapshots(req, query)
		}
		'/v1/kv/export' {
			return h.handle_kv_export(req)
		}
		'/v1/kv/import' {
			return h.handle_kv_import(req)
		}
		'/v1/kv/pivot' {
			return h.handle_kv_pivot(req)
		}
		'/v1/telemetry' {
			return h.handle_telemetry(req)
		}
		'/v1/prewarm' {
			return h.handle_prewarm(req)
		}
		'/api/expert-heat' {
			if req.method != .get {
				return err_resp(.method_not_allowed, 'GET required on /api/expert-heat', 'method_not_allowed')
			}
			body := if h.expert_heat != unsafe { nil } {
				h.expert_heat.to_json(16)
			} else {
				'{"num_layers":0,"num_experts":0,"total_routes":0,"top_experts":[],"layer_entropy":[]}'
			}
			return json_resp(.ok, body)
		}
		'/debug/kernel-coverage' {
			if req.method != .get {
				return err_resp(.method_not_allowed, 'GET required on /debug/kernel-coverage', 'method_not_allowed')
			}
			base_body := if h.kernel_watchdog != unsafe { nil } {
				h.kernel_watchdog.to_json()
			} else {
				'{"status":"ok","graph_hits":0,"graph_misses":0,"graph_hit_rate":0.0000,"eager_fallbacks":0,"vision_calls":0,"disk_restores":0,"faulted_jobs":0}'
			}
			flags_json := '"kernel_flags":{"deterministic":${cuda.get_deterministic_mode()},"moe_ballot_verify":${cuda.get_moe_ballot_verify_enabled() != 0},"moe_lda":${cuda.get_moe_lda_enabled() != 0},"nvfp4_4over6":${cuda.get_nvfp4_4over6_enabled() != 0},"prefill_nvfp4":${cuda.get_prefill_nvfp4_enabled() != 0}},"step_us":{"fwd":${h.metrics.step_fwd_us:.1f},"commit":${h.metrics.step_commit_us:.1f},"aux":${h.metrics.step_aux_us:.1f},"draft":${h.metrics.step_draft_us:.1f}}'
			body := if base_body.ends_with('}') {
				'${base_body[..base_body.len - 1]},${flags_json}}'
			} else {
				base_body
			}
			return json_resp(.ok, body)
		}
		'/mcp' {
			return h.handle_mcp(req)
		}
		'/v1/ws/prefill' {
			ws_out := handle_ws_prefill_message(mut h, req.data)
			if ws_out.contains('"error"') {
				return json_resp(.bad_request, ws_out)
			}
			return json_resp(.ok, ws_out)
		}
		'/slots' {
			return h.handle_slots_list(req)
		}
		'/sleep' {
			return h.handle_sleep(req)
		}
		'/wake' {
			return h.handle_wake(req)
		}
		'/compact', '/v1/compact' {
			return h.handle_compact_continuation(req)
		}
		'/v1/cache/peek' {
			return h.handle_cache_peek(req)
		}
		'/v1/cache/release' {
			return h.handle_cache_release(req)
		}
		'/v1/cache/clear' {
			return h.handle_cache_clear(req)
		}
		'/v1/admin/hibernate' {
			return h.handle_admin_hibernate(req)
		}
		'/v1/cache/memory' {
			return h.handle_cache_memory(req)
		}
		'/v1/replica/identity' {
			return h.handle_replica_identity_v2(req)
		}
		'/admin/knobs', '/knobs', '/v1/knobs' {
			if req.method == .post {
				m := decode_json_object(req.data) or {
					return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
				mut updates := map[string]string{}
				for k, v in m {
					updates[k] = v.str()
				}
				ep := h.cfg_store.update_knobs(updates) or {
					return knob_err_resp('${err}')
				}
				next_cfg := h.cfg_store.snapshot()
				mut mdl_ref := h.opts.model
				h.run_serialized(fn [next_cfg, mut mdl_ref] () {
					cuda.set_moe_ballot_verify_enabled(if next_cfg.moe_ballot_verify_enabled {
						1
					} else {
						0
					})
					cuda.set_nvfp4_4over6_enabled(if next_cfg.nvfp4_4over6_enabled {
						1
					} else {
						0
					})
					cuda.set_moe_lda_enabled(if next_cfg.moe_lda_enabled { 1 } else { 0 })
					if mdl_ref != unsafe { nil } {
						// Always synchronize compute stream BEFORE destroying ANY CUDA graph,
						// and invalidate both graph_runner and mtp_head.step_graph on knob change.
						cuda.stream_synchronize(mdl_ref.streams.compute)
						mdl_ref.cfg = next_cfg
						mdl_ref.graph_runner.invalidate_captured()
						if mdl_ref.mtp_head.step_graph != unsafe { nil }
							|| mdl_ref.mtp_head.step_exec != unsafe { nil } {
							cuda.graph_destroy_pair(mdl_ref.mtp_head.step_graph, mdl_ref.mtp_head.step_exec)
							mdl_ref.mtp_head.step_graph = unsafe { nil }
							mdl_ref.mtp_head.step_exec = unsafe { nil }
							mdl_ref.mtp_head.step_graph_captured = false
						}
					}
				})
				return json_resp(.ok, '{"ok":true,"epoch":${ep}}')
			}
			cfg := h.cfg_store.snapshot()
			return json_resp(.ok, cfg.knobs_json(true))
		}
		'/admin/reallocate' {
			if req.method != .post {
				return err_resp(.method_not_allowed, 'POST required on /admin/reallocate', 'method_not_allowed')
			}
			m := decode_json_object(req.data) or {
				return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			mut req_batch := if v := m['max_batch_size'] { v.int() } else { 0 }
			req_seq := if v := m['max_seq_len'] { v.int() } else { 0 }
			req_total_kv := if v := m['total_kv_tokens'] { v.i64() } else { i64(-1) }
			has_reserve := 'vram_reserve_gib' in m
			req_reserve := if v := m['vram_reserve_gib'] { v.f64() } else { -1.0 }
			// Drain active requests (up to 5s) before running reallocation barrier.
			deadline := time.sys_mono_now() + 5_000_000_000
			for {
				h.metrics.mu.@lock()
				active := h.metrics.active_jobs
				h.metrics.mu.unlock()
				if active == 0 {
					break
				}
				if time.sys_mono_now() >= deadline {
					return err_resp(.conflict, 'Active requests did not drain within 5s (${active} active)', 'busy')
				}
				time.sleep(10 * time.millisecond)
			}
			mut resp := http.Response{}
			mut resp_ptr := &resp
			mut cs_ref := h.cfg_store
			mut mdl_ref := h.opts.model
			mut pt_ref := h.pt
			mut sched_ref := h.sched
			mut metrics_ref := h.metrics
			h.run_serialized(fn [mut cs_ref, mut mdl_ref, mut pt_ref, mut sched_ref, mut metrics_ref, has_reserve, req_reserve, req_batch, req_seq, req_total_kv, mut resp_ptr] () {
				metrics_ref.mu.@lock()
				recheck := metrics_ref.active_jobs
				metrics_ref.mu.unlock()
				if recheck != 0 {
					unsafe {
						*resp_ptr = err_resp(.conflict, 'Active requests did not drain (${recheck} active)', 'busy')
					}
					return
				}
				mut eff_batch := req_batch
				if has_reserve {
					_ = cs_ref.set_vram_reserve_gib(req_reserve) or {
						unsafe {
							*resp_ptr = knob_err_resp('${err}')
						}
						return
					}
					if eff_batch <= 0 && mdl_ref != unsafe { nil } {
						cur_snap := cs_ref.snapshot()
						kv_for_calc := if req_total_kv > 0 {
							req_total_kv
						} else {
							config.total_context_tokens(cur_snap)
						}
						eff_batch = mdl_ref.dynamic_slots_for_reserve(req_reserve, kv_for_calc)
					}
				}
				next_cfg := cs_ref.reallocate_capacity(eff_batch, req_seq, req_total_kv) or {
					unsafe {
						*resp_ptr = knob_err_resp('${err}')
					}
					return
				}
				mut reallocated_gpu := false
				if mdl_ref != unsafe { nil } {
					cuda.stream_synchronize(mdl_ref.streams.compute)
					mdl_ref.reallocate_kv_gdn_arenas(next_cfg.max_batch_size, next_cfg.max_seq_len,
						next_cfg.total_kv_tokens) or {
						unsafe {
							*resp_ptr = err_resp(.internal_server_error, 'GPU arena reallocation failed: ${err}', 'reallocate_failed')
						}
						return
					}
					mdl_ref.cfg = next_cfg
					reallocated_gpu = true
				}
				eff_kv := config.total_context_tokens(next_cfg)
				if pt_ref != unsafe { nil } {
					ps := if pt_ref.page_size > 0 { pt_ref.page_size } else { 256 }
					new_pages := int((eff_kv + i64(ps) - 1) / i64(ps))
					pt_ref.reset(new_pages)
				}
				sched_ref.reset_radix_cache()
				unsafe {
					*resp_ptr = json_resp(.ok, '{"ok":true,"reallocated_gpu":${reallocated_gpu},"epoch":${next_cfg.epoch},"max_batch_size":${next_cfg.max_batch_size},"max_seq_len":${next_cfg.max_seq_len},"total_kv_tokens":${next_cfg.total_kv_tokens},"vram_reserve_gib":${next_cfg.vram_reserve_gib:.2f},"effective_kv_tokens":${eff_kv}}')
				}
			})
			return resp
		}
		'/admin/loop_count', '/loop_count' {
			if req.method == .post {
				m := decode_json_object(req.data) or {
					return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
				n := (m['loop_count'] or { m['loop_passes'] or { json2.Any(1) } }).str()
				ep := h.cfg_store.set_knob('loop_passes', n) or {
					return knob_err_resp('${err}')
				}
				next_cfg := h.cfg_store.snapshot()
				mut mdl_ref := h.opts.model
				h.run_serialized(fn [next_cfg, mut mdl_ref] () {
					if mdl_ref != unsafe { nil } {
						mdl_ref.cfg = next_cfg
					}
				})
				return json_resp(.ok, '{"ok":true,"loop_passes":${next_cfg.loop_passes},"epoch":${ep}}')
			}
			return json_resp(.ok, '{"loop_passes":${h.cfg_store.snapshot().loop_passes}}')
		}
		'/admin/benchmark' {
			if req.method != .get {
				return err_resp(.method_not_allowed, 'GET required on /admin/benchmark', 'method_not_allowed')
			}
			cfg := h.cfg_store.snapshot()
			h.metrics.mu.@lock()
			req_tot := h.metrics.requests_total
			prompt_tot := h.metrics.prompt_tokens_total
			comp_tot := h.metrics.completion_tokens_total
			ttft_sum := h.metrics.ttft_ms_sum
			ttft_n := h.metrics.ttft_samples
			dec_sum := h.metrics.decode_ms_sum
			lp_tok := h.metrics.last_prefill_tokens
			lp_ms := h.metrics.last_prefill_ms
			lp_tps := h.metrics.last_prefill_tps
			ld_tok := h.metrics.last_decode_tokens
			ld_ms := h.metrics.last_decode_ms
			ld_tps := h.metrics.last_decode_tps
			l_ttft := h.metrics.last_ttft_ms
			tpl_ff_chunks := h.metrics.tpl_ff_chunks
			tpl_ff_toks := h.metrics.tpl_ff_tokens
			b_hook_acc := h.metrics.hook_accepted_draft
			b_hook_prop := h.metrics.hook_proposed_draft
			b_df_drafts := h.metrics.dflash_drafts_total
			b_df_ctx := h.metrics.dflash_ctx_kv_appends_total
			h.metrics.mu.unlock()
			mut sched_m := h.sched.metrics()
			mut sb := model.StageBreakdown{}
			mut disk_bytes := u64(0)
			mut sched_ref := h.sched
			mut mdl_ref := h.opts.model
			mut disk_ref := h.disk
			mut sm_ptr := &sched_m
			mut sb_ptr := &sb
			mut db_ptr := &disk_bytes
			h.run_serialized(fn [mut sched_ref, mut mdl_ref, mut disk_ref, cfg, mut sm_ptr, mut sb_ptr, mut db_ptr] () {
				unsafe {
					*sm_ptr = sched_ref.metrics()
					*db_ptr = if disk_ref != unsafe { nil } { disk_ref.stats().used_bytes } else { u64(0) }
					if mdl_ref != unsafe { nil } {
						*sb_ptr = mdl_ref.stage_breakdown()
					} else if cfg.profile_stages {
						*sb_ptr = model.StageBreakdown{
							enabled: true
						}
					}
				}
			})
			radix_hits := sched_m.radix_prefix_hits
			radix_toks := sched_m.radix_prefix_tokens
			radix_pages := sched_m.radix_cached_pages
			avg_ttft := if ttft_n > 0 { ttft_sum / f64(ttft_n) } else if l_ttft > 0.0 { l_ttft } else { 0.0 }
			avg_dec_tps := if dec_sum > 0.0 { f64(comp_tot) / (dec_sum / 1000.0) } else if ld_tps > 0.0 { ld_tps } else { 0.0 }
			eff_kv := config.total_context_tokens(cfg)
			b_alarms := h.collect_wiring_alarms(cfg, sched_m, req_tot,
				b_hook_acc + sched_m.acc_a, b_hook_prop + sched_m.acc_w, b_df_drafts, b_df_ctx,
				h.sched.recovery.is_eager_fallback())
			return json_resp(.ok, '{"epoch":${cfg.epoch},"requests_total":${req_tot},"prompt_tokens_total":${prompt_tot},"completion_tokens_total":${comp_tot},"avg_ttft_ms":${avg_ttft:.3f},"avg_decode_tps":${avg_dec_tps:.3f},"last_prefill_tokens":${lp_tok},"last_prefill_ms":${lp_ms:.3f},"last_prefill_tps":${lp_tps:.3f},"last_decode_tokens":${ld_tok},"last_decode_ms":${ld_ms:.3f},"last_decode_tps":${ld_tps:.3f},"last_ttft_ms":${l_ttft:.3f},"radix_prefix_hits":${radix_hits},"radix_prefix_tokens":${radix_toks},"radix_cached_pages":${radix_pages},"prefix_ram_pages":${sched_m.prefix_ram_pages},"prefix_disk_pages":${sched_m.prefix_disk_pages},"prefix_ram_hits":${sched_m.prefix_ram_hits},"prefix_disk_hits":${sched_m.prefix_disk_hits},"disk_tier_bytes":${disk_bytes},"sysmem_kv_mb":${cfg.sysmem_kv_mb},"sysmem_recurrent_mb":${cfg.sysmem_recurrent_mb},"disk_cache_mb":${cfg.disk_cache_mb},"tpl_ff_chunks":${tpl_ff_chunks},"tpl_ff_tokens":${tpl_ff_toks},"photon_enabled":${cfg.photon_enabled},"draft_tokens":${cfg.draft_tokens},"ev_draft_enabled":${cfg.ev_draft_enabled},"total_kv_tokens":${eff_kv},"dflash_drafts_total":${b_df_drafts},"dflash_ctx_kv_appends_total":${b_df_ctx},"wiring_alarms_total":${b_alarms.len},"wiring_alarms":${wiring_alarms_json(b_alarms)},"profile_stages":${cfg.profile_stages},"stage_profiling_enabled":${sb.enabled},"stages":{"ple_ms":${sb.ple_ms:.3f},"gr_mix_ms":${sb.gr_mix_ms:.3f},"gdn_proj_ms":${sb.gdn_proj_ms:.3f},"gdn_recur_ms":${sb.gdn_recur_ms:.3f},"qsa_proj_ms":${sb.qsa_proj_ms:.3f},"qsa_attn_ms":${sb.qsa_attn_ms:.3f},"moe_route_ms":${sb.moe_route_ms:.3f},"moe_experts_ms":${sb.moe_experts_ms:.3f},"shared_expert_ms":${sb.shared_expert_ms:.3f},"lm_head_sample_ms":${sb.lm_head_sample_ms:.3f}}}')
		}
		'/metrics' {
			return h.handle_metrics(req, query)
		}
		'/admin' {
			if req.method == .get {
				return text_resp(.ok, 'text/html; charset=utf-8', admin_html())
			}
			return err_resp(.method_not_allowed, 'method not allowed on /admin', 'method_not_allowed')
		}
		'/admin/app.js' {
			if req.method == .get {
				return text_resp(.ok, 'application/javascript; charset=utf-8', admin_js())
			}
			return err_resp(.method_not_allowed, 'method not allowed on /admin/app.js', 'method_not_allowed')
		}
		'/admin/hosts' {
			if req.method != .get {
				return err_resp(.method_not_allowed, 'GET required on /admin/hosts', 'method_not_allowed')
			}
			cfg := h.cfg_store.snapshot()
			return json_resp(.ok, parse_cluster_hosts_json(cfg.cluster_hosts))
		}
		else {
			if path.starts_with('/v1/models/') {
				want_id := path['/v1/models/'.len..].trim_space()
				if req.method != .get {
					return err_resp(.method_not_allowed, 'GET required on /v1/models/{id}', 'method_not_allowed')
				}
				cfg := h.cfg_store.snapshot()
				if want_id.len > 0 && want_id == cfg.served_name {
					created := time.now().unix()
					return json_resp(.ok, '{"id":${jstr(cfg.served_name)},"object":"model","created":${created},"owned_by":"engine-synthesis","max_model_len":${cfg.max_seq_len}}')
				}
				return err_resp(.not_found, 'Model `${want_id}` not found', 'model_not_found')
			}
			if path.starts_with('/v1/cache/run/') {
				return h.handle_cache_run(req, path.all_after('/v1/cache/run/'))
			}
			if path.starts_with('/slots/') {
				slot_id_str := path.all_after('/slots/')
				if slot_id_str.len > 0 && !slot_id_str.contains('/') {
					return h.handle_slots_action(req, slot_id_str, query)
				}
			}
			if path.all_after('/v1/responses/') != path && path.starts_with('/v1/responses/') {
				id := path.all_after('/v1/responses/')
				if req.method == .get {
					return h.handle_get_response(id)
				}
				if req.method == .delete {
					return h.handle_delete_response(id)
				}
				return responses_err(.method_not_allowed, 'Only GET and DELETE are defined for /v1/responses/{{id}}.', 'invalid_request_error', '', 'method_not_allowed')
			}
			if p3_resp := h.try_handle_p3_route(req, path, query) {
				return p3_resp
			}
			return err_resp(.not_found, 'Unknown endpoint ${path}', 'not_found')
		}
	}
}

fn parse_cluster_hosts_json(raw string) string {
	trimmed := raw.trim_space()
	if trimmed.len == 0 {
		return '{"hosts":[]}'
	}
	mut items := []string{}
	for part in trimmed.split(',') {
		p := part.trim_space()
		if p.len == 0 || p.contains('\r') || p.contains('\n') {
			continue
		}
		mut label := ''
		mut url := ''
		if p.contains('=') {
			label = p.all_before('=').trim_space()
			url = p.all_after('=').trim_space()
		} else {
			url = p
			label = p.all_after('://').all_before('/')
		}
		low := url.to_lower()
		if !(low.starts_with('http://') || low.starts_with('https://')) {
			continue
		}
		if url.contains('\r') || url.contains('\n') || url.contains(' ') || label.contains('\r') || label.contains('\n') {
			continue
		}
		if label.len == 0 {
			label = url
		}
		items << '{"label":${jstr(label)},"url":${jstr(url)}}'
	}
	return '{"hosts":[${items.join(',')}]}'
}

@[heap]
struct SseEmitState {
pub mut:
	headers_sent bool
	write_ok     bool = true
	tool_idx     int
	seq_num      int
	blk_idx      int
	blk_type     string
	text_sb      strings.Builder = strings.new_builder(256)
}

fn sse_headers_string_for_req(req http.Request) string {
	orig := resolve_cors_origin(req)
	cors_hdr := if orig.len > 0 {
		if orig == '*' {
			'Access-Control-Allow-Origin: *\r\n'
		} else {
			'Access-Control-Allow-Origin: ${orig}\r\nVary: Origin\r\n'
		}
	} else {
		''
	}
	return 'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n${cors_hdr}\r\n'
}

fn sse_headers_string() string {
	return sse_headers_string_for_req(http.Request{})
}

fn write_sse_headers(mut conn net.TcpConn) ! {
	conn.write_string(sse_headers_string())!
}

fn write_sse_chunk(mut conn net.TcpConn, data string) ! {
	if data.len == 0 {
		return
	}
	conn.write_string('${data.len:x}\r\n${data}\r\n')!
}

fn write_sse_end(mut conn net.TcpConn) ! {
	conn.write_string('0\r\n\r\n')!
}

fn write_http_response_pooled(mut conn net.TcpConn, mut pool ServerBufferPool, orig http.Response, keep_alive bool) ! {
	mut resp := orig
	match resp.http_version {
		'1.0', '1.1', '2.0' {}
		else {
			resp.set_version(.v1_1)
		}
	}
	if resp.status_code >= 100 && resp.status_code <= 599 {
		if resp.status_msg == '' {
			resp.status_msg = http.status_from_int(resp.status_code).str()
		}
	} else if resp.status_code == 0 {
		resp.set_status(.ok)
	} else {
		resp.set_status(.internal_server_error)
	}
	if !resp.header.contains(.content_length) {
		resp.header.set(.content_length, '${resp.body.len}')
	}
	if !resp.header.contains(.connection) {
		if keep_alive {
			resp.header.set(.connection, 'keep-alive')
		} else {
			resp.header.set(.connection, 'close')
		}
	}
	raw := resp.bytes()
	if pool != unsafe { nil } {
		mut buf := pool.acquire(raw.len)
		buf << raw
		conn.write(buf) or {
			pool.release(mut buf)
			return err
		}
		pool.release(mut buf)
		return
	}
	conn.write(raw)!
}

fn write_http_response(mut conn net.TcpConn, orig http.Response, keep_alive bool) ! {
	mut nil_pool := &ServerBufferPool(unsafe { nil })
	write_http_response_pooled(mut conn, mut nil_pool, orig, keep_alive)!
}

fn parse_chunk_size_strict(size_hex string, max_val u64) !u64 {
	if size_hex.len == 0 || size_hex.len > 16 {
		return error('invalid chunk size')
	}
	mut val := u64(0)
	for b in size_hex.bytes() {
		d := hex_digit_val(b)
		if d < 0 {
			return error('invalid hex digit in chunk size')
		}
		if val > (max_val >> 4) {
			return error('request body too large')
		}
		val = (val << 4) | u64(d)
		if val > max_val {
			return error('request body too large')
		}
	}
	return val
}

fn parse_content_length_strict(s string) !u64 {
	t := s.trim_space()
	if t.len == 0 || t.len > 20 {
		return error('invalid content-length')
	}
	mut val := u64(0)
	max_u64 := u64(0x7fffffffffffffff)
	for b in t.bytes() {
		if b < `0` || b > `9` {
			return error('invalid content-length')
		}
		d := u64(b - `0`)
		if val > (max_u64 - d) / 10 {
			return error('content-length overflow')
		}
		val = val * 10 + d
	}
	return val
}

fn read_exact_bytes(mut reader io.BufferedReader, mut buf []u8, mut conn net.TcpConn, deadline_ns u64) ! {
	mut got := 0
	for got < buf.len {
		now := time.sys_mono_now()
		if now >= deadline_ns {
			return error('request read deadline exceeded')
		}
		rem := deadline_ns - now
		conn.set_read_timeout(time.Duration(i64(rem)))
		n := reader.read(mut buf[got..])!
		if n <= 0 {
			return error('unexpected EOF in request body')
		}
		got += n
	}
}

fn read_chunked_request_body(mut reader io.BufferedReader, mut conn net.TcpConn, max_body_size int, deadline_ns u64) !string {
	mut out := []u8{}
	max_u := u64(max_body_size)
	for {
		now := time.sys_mono_now()
		if now >= deadline_ns {
			return error('request read deadline exceeded')
		}
		conn.set_read_timeout(time.Duration(i64(deadline_ns - now)))
		line := reader.read_line(max_len: 8192)!
		size_hex := line.all_before(';').trim_space()
		chunk_len_u := parse_chunk_size_strict(size_hex, max_u)!
		if chunk_len_u == 0 {
			mut trailers := 0
			for {
				tnow := time.sys_mono_now()
				if tnow >= deadline_ns {
					return error('request read deadline exceeded')
				}
				conn.set_read_timeout(time.Duration(i64(deadline_ns - tnow)))
				trailer := reader.read_line(max_len: 8192)!
				if trailer.len == 0 {
					break
				}
				trailers++
				if trailers > 64 {
					return error('too many chunked trailers')
				}
			}
			break
		}
		chunk_len := int(chunk_len_u)
		if max_body_size > 0 && u64(out.len) + chunk_len_u > max_u {
			return error('request body too large')
		}
		mut buf := []u8{len: chunk_len}
		read_exact_bytes(mut reader, mut buf, mut conn, deadline_ns)!
		mut crlf := []u8{len: 2}
		read_exact_bytes(mut reader, mut crlf, mut conn, deadline_ns)!
		if crlf[0] != `\r` || crlf[1] != `\n` {
			return error('missing CRLF after chunk data')
		}
		out << buf
	}
	return out.bytestr()
}

fn http_read_deadline_ns() u64 {
	raw := os.getenv('ESV_READ_DEADLINE_SEC').trim_space()
	mut sec := 30
	if raw.len > 0 {
		v := raw.int()
		if v > 0 && v <= 300 {
			sec = v
		}
	}
	return u64(sec) * u64(1_000_000_000)
}

fn http_write_timeout() time.Duration {
	raw := os.getenv('ESV_WRITE_TIMEOUT_SEC').trim_space()
	mut sec := 30
	if raw.len > 0 {
		v := raw.int()
		if v > 0 && v <= 600 {
			sec = v
		}
	}
	return time.Duration(sec) * time.second
}

fn read_http1_request_checked(mut h Handler, mut reader io.BufferedReader, mut conn net.TcpConn) (http.Request, ?http.Response, bool) {
	max_body_size := 64 * 1024 * 1024
	read_budget_ns := http_read_deadline_ns()
	deadline_ns := time.sys_mono_now() + read_budget_ns
	conn.set_read_timeout(time.Duration(i64(read_budget_ns)))
	mut req := http.parse_request_head(mut reader) or {
		if err is http.RequestHeaderLimitError {
			return http.Request{}, err_resp(.request_header_fields_too_large,
				'Request header block exceeds 64 KiB limit', 'headers_too_large'), true
		}
		if err is io.Eof {
			return http.Request{}, none, false
		}
		emsg := err.msg().to_lower()
		if emsg.contains('timed out') || emsg.contains('timeout') {
			return http.Request{}, err_resp(.request_timeout, 'Request read deadline exceeded', 'request_timeout'), true
		}
		if emsg.contains('eof') || emsg.contains('reset by peer') || emsg.contains('broken pipe')
			|| emsg.contains('closed') {
			return http.Request{}, none, false
		}
		return http.Request{}, err_resp(.bad_request, 'Malformed HTTP request: ${err.msg()}', 'invalid_http_request'), true
	}
	if time.sys_mono_now() >= deadline_ns {
		return req, err_resp(.request_timeout, 'Request read deadline exceeded', 'request_timeout'), true
	}
	path := req.url.all_before('?')
	validate_request_path(path) or {
		return req, err_resp(.bad_request, err.msg(), 'invalid_request_path'), true
	}
	te_vals := req.header.values(.transfer_encoding)
	cl_vals := req.header.values(.content_length)
	has_te := te_vals.len > 0
	has_cl := cl_vals.len > 0
	if has_te && has_cl {
		return req, err_resp(.bad_request, 'Conflicting Transfer-Encoding and Content-Length headers', 'invalid_framing'), true
	}
	if cl_vals.len > 1 {
		return req, err_resp(.bad_request, 'Duplicate Content-Length headers', 'duplicate_content_length'), true
	}
	mut expected_cl := u64(0)
	if has_cl {
		expected_cl = parse_content_length_strict(cl_vals[0]) or {
			return req, err_resp(.bad_request, 'Invalid Content-Length header', 'invalid_content_length'), true
		}
		if expected_cl > u64(max_body_size) {
			return req, err_resp(.request_entity_too_large, 'Request body exceeds 64 MiB limit', 'payload_too_large'), true
		}
	}
	// Check auth BEFORE sending 100 Continue or buffering a large request body.
	if req.method != .options {
		auth_ok, auth_status, auth_code := h.check_scoped_auth(req, path)
		if !auth_ok {
			auth_msg := if auth_status == .forbidden { 'Forbidden: insufficient API key scope' } else { 'Unauthorized' }
			return req, strip_cors_if_sensitive(err_resp(auth_status, auth_msg, auth_code),
				path), true
		}
	}
	if exp := req.header.get(.expect) {
		if exp.trim_space().to_lower() == '100-continue' {
			conn.write_string('HTTP/1.1 100 Continue\r\n\r\n') or {
				return req, none, false
			}
		}
	}
	if has_te {
		te_joined := te_vals.join(',').to_lower()
		if !has_header_token(te_joined, 'chunked') {
			return req, err_resp(.bad_request, 'Unsupported Transfer-Encoding', 'unsupported_transfer_encoding'), true
		}
		body := read_chunked_request_body(mut reader, mut conn, max_body_size, deadline_ns) or {
			msg := err.msg()
			if msg.contains('too large') {
				return req, err_resp(.request_entity_too_large, msg, 'payload_too_large'), true
			}
			return req, err_resp(.bad_request, msg, 'invalid_chunked_body'), true
		}
		req.data = body
		return req, none, true
	}
	if expected_cl > 0 {
		mut body := []u8{len: int(expected_cl)}
		read_exact_bytes(mut reader, mut body, mut conn, deadline_ns) or {
			if err.msg().contains('deadline exceeded') {
				return req, err_resp(.request_timeout, 'Request read deadline exceeded', 'request_timeout'), true
			}
			return req, err_resp(.bad_request, 'Truncated request body: ${err}', 'truncated_body'), true
		}
		req.data = body.bytestr()
	}
	return req, none, true
}

fn detect_streaming_sse_request(req http.Request, path string) (bool, map[string]json2.Any) {
	if req.method != .post {
		return false, map[string]json2.Any{}
	}
	norm_path := if path.len > 1 { path.trim_right('/') } else { path }
	if norm_path !in ['/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages', '/v1/v1/messages'] {
		return false, map[string]json2.Any{}
	}
	if !req.data.contains('"stream"') {
		return false, map[string]json2.Any{}
	}
	if m := decode_json_object(req.data) {
		if sv := m['stream'] {
			match sv {
				bool {
					if sv {
						return true, m
					}
				}
				else {}
			}
		}
	}
	return false, map[string]json2.Any{}
}

pub fn serve_tcp_conn(mut h Handler, mut conn net.TcpConn) {
	defer {
		conn.close() or {}
	}
	enable_tcp_nodelay(&conn)
	h.set_thread_conn_fd(conn.handle)
	defer {
		h.clear_thread_conn_fd()
	}
	conn.set_read_timeout(time.Duration(i64(http_read_deadline_ns())))
	conn.set_write_timeout(http_write_timeout())
	peer_ip := conn.peer_ip() or { 'local' }

	mut reader := io.new_buffered_reader(reader: conn)
	defer {
		unsafe {
			reader.free()
		}
	}

	mut req_count := 0
	for {
		req, err_opt, ok := read_http1_request_checked(mut h, mut reader, mut conn)
		if !ok {
			return
		}
		if err_r := err_opt {
			write_http_response_pooled(mut conn, mut h.buf_pool, err_r, false) or {}
			drain_before_close(mut conn, 65536)
			return
		}
		req_count++
		raw_path := req.url.all_before('?')
		path := if raw_path.len > 1 { raw_path.trim_right('/') } else { raw_path }

		if is_websocket_upgrade(req, path) {
			if !h.check_loopback_dns_rebinding(req, path) {
				write_http_response(mut conn, err_resp(.forbidden, 'Forbidden: non-loopback Host/Origin on loopback-bound endpoint', 'dns_rebinding_blocked'), false) or {}
				return
			}
			if !rate_limit_allow_client(request_client_key(req, peer_ip)) {
				write_http_response(mut conn, err_resp(.too_many_requests, 'Rate limit exceeded', 'rate_limit_exceeded'), false) or {}
				return
			}
			ws_auth_ok, ws_auth_status, ws_auth_code := h.check_scoped_auth(req, path)
			if !ws_auth_ok {
				ws_auth_msg := if ws_auth_status == .forbidden { 'Forbidden: insufficient API key scope' } else { 'Unauthorized' }
				write_http_response(mut conn, err_resp(ws_auth_status, ws_auth_msg, ws_auth_code),
					false) or {}
				return
			}
			if path == '/v1/ws/prefill' {
				h.serve_prefill_websocket(req, mut reader, mut conn)
			} else {
				h.serve_responses_websocket(req, mut reader, mut conn)
			}
			return
		}

		is_sse, mut sse_map := detect_streaming_sse_request(req, path)
		if is_sse {
			if !h.check_loopback_dns_rebinding(req, path) {
				write_http_response_pooled(mut conn, mut h.buf_pool, err_resp(.forbidden, 'Forbidden: non-loopback Host/Origin on loopback-bound endpoint', 'dns_rebinding_blocked'), false) or {}
				drain_before_close(mut conn, 65536)
				return
			}
			if !rate_limit_allow_client(request_client_key(req, peer_ip)) {
				write_http_response_pooled(mut conn, mut h.buf_pool, err_resp(.too_many_requests, 'Rate limit exceeded', 'rate_limit_exceeded'), false) or {}
				drain_before_close(mut conn, 65536)
				return
			}
			sse_auth_ok, sse_auth_status, sse_auth_code := h.check_scoped_auth(req, path)
			if !sse_auth_ok {
				sse_auth_msg := if sse_auth_status == .forbidden { 'Forbidden: insufficient API key scope' } else { 'Unauthorized' }
				write_http_response_pooled(mut conn, mut h.buf_pool, err_resp(sse_auth_status, sse_auth_msg, sse_auth_code),
					false) or {}
				drain_before_close(mut conn, 65536)
				return
			}
			if prog_hdr := req.header.get_custom('X-ES-Include-Progress') {
				hv := prog_hdr.trim_space().to_lower()
				if hv == '1' || hv == 'true' || hv == 'yes' {
					sse_map['return_progress'] = json2.Any(true)
				}
			}
			match path {
				'/v1/chat/completions' {
					h.stream_chat_completions_map(sse_map, mut conn)
				}
				'/v1/completions' {
					h.stream_completions_map(sse_map, mut conn)
				}
				'/v1/responses' {
					h.stream_responses_map(sse_map, mut conn)
				}
				'/v1/messages', '/v1/v1/messages' {
					h.stream_anthropic_messages_map(sse_map, mut conn)
				}
				else {}
			}
			return
		}

		resp := h.handle(req)
		req_conn := req.header.get(.connection) or { '' }
		resp_conn := resp.header.get(.connection) or { '' }
		keep_alive := if req_count >= 100 {
			false
		} else if has_header_token(resp_conn, 'close') {
			false
		} else if has_header_token(req_conn, 'close') {
			false
		} else if has_header_token(req_conn, 'keep-alive') {
			true
		} else {
			req.version == .v1_1
		}
		write_http_response_pooled(mut conn, mut h.buf_pool, resp, keep_alive) or { return }
		if !keep_alive {
			return
		}
	}
}
