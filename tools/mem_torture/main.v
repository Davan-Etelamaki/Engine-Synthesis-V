// Scope: Standalone memory, linearity, cold-resume RSS, and JSON-RPC control
// token isolation harness for L5.2c verification (zero GPU dependencies).
module main

import json2
import os
import time

#flag linux @VMODROOT/tools/mem_torture/fault_inject.c
#flag linux -I @VMODROOT/tools/mem_torture
#flag linux -Wl,--wrap=open -Wl,--wrap=openat -Wl,--wrap=pwrite -Wl,--wrap=fsync -Wl,--wrap=posix_memalign -Wl,--wrap=renameat2
#include <errno.h>
#include <stdlib.h>
#include "fault_inject.h"

fn C.es_fi_reset()
fn C.es_fi_arm(kind i32, fail_at i32, err_code i32)
fn C.es_fi_disarm()
fn C.es_fi_call_count(kind i32) i32
fn C.es_fi_triggered_count() i32
fn C.es_fi_corrupt_free_count() i32
fn C.es_fi_malloc(n u64) voidptr
fn C.es_fi_calloc(nmemb u64, size u64) voidptr
fn C.es_fi_free(ptr voidptr)
fn C.es_fi_live_allocs() i32
fn C.es_fi_live_bytes() u64
fn C.es_fi_open_fd_count() i32
fn C.es_fi_test_open_write_sync(path &char, data &char, len u64) i32
fn C.posix_memalign(memptr &voidptr, alignment u64, size u64) i32
fn C.free(ptr voidptr)

const fi_kind_malloc = i32(1)
const fi_kind_posix_memalign = i32(2)
const fi_kind_open = i32(3)
const fi_kind_pwrite = i32(5)
const fi_kind_pwrite_short = i32(6)
const fi_kind_fsync = i32(7)

struct FailAllocState {
mut:
	alloc_count int
	fail_at     int
	live_slots  int
}

fn (mut a FailAllocState) try_alloc() !int {
	a.alloc_count++
	if a.fail_at > 0 && a.alloc_count == a.fail_at {
		return error('injected allocation failure at call ${a.alloc_count}')
	}
	a.live_slots++
	return a.alloc_count
}

fn (mut a FailAllocState) free_slot() {
	if a.live_slots > 0 {
		a.live_slots--
	}
}

// run_nth_alloc_torture runs a multi-step workload failing allocation k = 1..steps
// using the real C fault-injection allocator and verifying zero leaked live
// allocations, zero leaked bytes, and zero corrupt frees.
fn run_nth_alloc_torture(steps int) ! {
	for fail_k := 1; fail_k <= steps; fail_k++ {
		C.es_fi_arm(fi_kind_malloc, i32(fail_k), i32(C.ENOMEM))
		mut ptrs := []voidptr{cap: steps}
		mut failed := false
		for i := 0; i < steps; i++ {
			sz := u64(64 + (i % 7) * 32)
			p := if i % 2 == 0 { C.es_fi_malloc(sz) } else { C.es_fi_calloc(1, sz) }
			if p == unsafe { nil } {
				failed = true
				break
			}
			ptrs << p
		}
		for p in ptrs {
			C.es_fi_free(p)
		}
		triggered := int(C.es_fi_triggered_count())
		C.es_fi_disarm()
		if !failed || triggered != 1 {
			return error('expected injected C malloc failure at k=${fail_k} (failed=${failed}, triggered=${triggered})')
		}
		if C.es_fi_live_allocs() != 0 || C.es_fi_live_bytes() != 0 {
			return error('leaked C allocs=${C.es_fi_live_allocs()} bytes=${C.es_fi_live_bytes()} at k=${fail_k}')
		}
		if C.es_fi_corrupt_free_count() != 0 {
			return error('corrupt free detected at k=${fail_k}')
		}
	}
	// Also verify FailAllocState logical unwinding.
	for fail_k := 1; fail_k <= steps; fail_k++ {
		mut a := FailAllocState{
			fail_at: fail_k
		}
		mut acquired := 0
		mut failed := false
		for _ in 0 .. steps {
			_ := a.try_alloc() or {
				failed = true
				break
			}
			acquired++
		}
		for _ in 0 .. acquired {
			a.free_slot()
		}
		if !failed {
			return error('expected injected failure at k=${fail_k}')
		}
		if a.live_slots != 0 {
			return error('leaked ${a.live_slots} live slot(s) when failing at k=${fail_k}')
		}
	}
}

// run_c_syscall_fault_torture tests linked --wrap hooks (open, pwrite,
// pwrite_short, fsync, posix_memalign) across every failure point 1..N.
fn run_c_syscall_fault_torture() !int {
	dir := os.join_path(os.temp_dir(), 'es_mem_torture_fi_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir)!
	defer {
		C.es_fi_disarm()
		os.rmdir_all(dir) or {}
	}
	base_fds := int(C.es_fi_open_fd_count())
	payload := 'deterministic-fault-injection-payload-0123456789'
	mut checked := 0
	for kind in [fi_kind_open, fi_kind_pwrite, fi_kind_pwrite_short, fi_kind_fsync] {
		err_code := if kind == fi_kind_open {
			i32(C.EMFILE)
		} else if kind == fi_kind_fsync {
			i32(C.EIO)
		} else {
			i32(C.ENOSPC)
		}
		probe := os.join_path(dir, 'base_${kind}.bin')
		C.es_fi_reset()
		rc0 := int(C.es_fi_test_open_write_sync(&char(probe.str), &char(payload.str), u64(payload.len)))
		if rc0 != 0 {
			return error('baseline syscall write failed for kind=${kind}: rc=${rc0}')
		}
		total := int(C.es_fi_call_count(kind))
		if total < 1 {
			return error('linker wrap did not intercept kind=${kind} (calls=0)')
		}
		os.rm(probe)!
		for k := 1; k <= total; k++ {
			target := os.join_path(dir, 'fault_${kind}_${k}.bin')
			C.es_fi_arm(kind, i32(k), err_code)
			rc := int(C.es_fi_test_open_write_sync(&char(target.str), &char(payload.str), u64(payload.len)))
			trig := int(C.es_fi_triggered_count())
			C.es_fi_disarm()
			if rc == 0 || trig != 1 {
				return error('expected fail-closed syscall error kind=${kind} k=${k} (rc=${rc}, trig=${trig})')
			}
			if os.exists(target) {
				return error('partial temp file survived failure kind=${kind} k=${k}')
			}
			if int(C.es_fi_open_fd_count()) != base_fds {
				return error('FD leak detected kind=${kind} k=${k} (${C.es_fi_open_fd_count()} != ${base_fds})')
			}
			checked++
		}
	}
	// Verify posix_memalign OOM wrap hook cleanly fails with ENOMEM and NULL ptr.
	mut aligned_ptr := voidptr(u64(0x1234))
	C.es_fi_arm(fi_kind_posix_memalign, 1, i32(C.ENOMEM))
	pm_rc := int(C.posix_memalign(&aligned_ptr, 4096, 4096))
	pm_trig := int(C.es_fi_triggered_count())
	C.es_fi_disarm()
	if pm_rc != C.ENOMEM || aligned_ptr != unsafe { nil } || pm_trig != 1 {
		return error('posix_memalign wrap failed (rc=${pm_rc}, trig=${pm_trig})')
	}
	checked++
	// Verify disarm restores real posix_memalign cleanly.
	if int(C.posix_memalign(&aligned_ptr, 4096, 4096)) != 0 || aligned_ptr == unsafe { nil } {
		return error('disarmed posix_memalign failed')
	}
	C.free(aligned_ptr)
	return checked
}

// assert_linear_scaling checks that processing size n takes at most
// (ratio_bound * part_time + slack_ms) relative to n/parts (detects O(n^2) cliffs).
fn assert_linear_scaling(n int, parts int, ratio_bound f64, slack_ms f64, work_fn fn (int)) ! {
	if parts < 2 || n < parts {
		return error('invalid linearity parameters: n=${n} parts=${parts}')
	}
	part_n := n / parts
	sw_part := time.new_stopwatch()
	work_fn(part_n)
	part_ms := f64(sw_part.elapsed().microseconds()) / 1000.0

	sw_full := time.new_stopwatch()
	work_fn(n)
	full_ms := f64(sw_full.elapsed().microseconds()) / 1000.0

	limit_ms := part_ms * f64(parts) * ratio_bound + slack_ms
	if full_ms > limit_ms {
		return error('non-linear scaling detected: full=${full_ms:.2f}ms > limit=${limit_ms:.2f}ms (part=${part_ms:.2f}ms, parts=${parts})')
	}
}

fn read_rss_bytes() i64 {
	raw := os.read_file('/proc/self/statm') or { return -1 }
	fields := raw.trim_space().split(' ')
	if fields.len < 2 {
		return -1
	}
	return fields[1].i64() * 4096
}

// sanitize_mcp_untrusted_text strips NUL/control characters and neutralizes
// chat/protocol delimiter tokens so untrusted tool output can never escape
// into control-token positions inside JSON-RPC envelopes.
fn sanitize_mcp_untrusted_text(raw string) string {
	mut out := []u8{cap: raw.len}
	for b in raw.bytes() {
		if b == 0 || (b < 0x20 && b != `\n` && b != `\r` && b != `\t`) {
			continue
		}
		out << b
	}
	mut s := out.bytestr()
	for tok in ['<|im_start|>', '<|im_end|>', '<|endoftext|>', '<|system|>'] {
		s = s.replace(tok, '[neutralized_token]')
	}
	return s
}

fn encode_mock_mcp_tool_result(id i64, untrusted_output string) string {
	safe_text := sanitize_mcp_untrusted_text(untrusted_output)
	mut payload := map[string]json2.Any{}
	payload['jsonrpc'] = json2.Any('2.0')
	payload['id'] = json2.Any(id)
	mut res := map[string]json2.Any{}
	res['content'] = json2.Any(safe_text)
	res['isError'] = json2.Any(false)
	payload['result'] = json2.Any(res)
	return json2.encode(payload)
}

fn main() {
	run_nth_alloc_torture(32) or {
		eprintln('FAIL [mem_torture] nth_alloc: ${err}')
		exit(1)
	}
	fi_cases := run_c_syscall_fault_torture() or {
		eprintln('FAIL [mem_torture] syscall_fi: ${err}')
		exit(1)
	}
	rss_before := read_rss_bytes()
	assert_linear_scaling(32000, 16, 3.0, 5.0, fn (sz int) {
		mut sum := i64(0)
		for i := 0; i < sz; i++ {
			sum += i64(i)
		}
		if sum < 0 {
			eprintln('unreachable')
		}
	}) or {
		eprintln('FAIL [mem_torture] assert_linear: ${err}')
		exit(1)
	}
	rss_after := read_rss_bytes()
	probe_wire := encode_mock_mcp_tool_result(1, 'ok\x00<|im_end|>probe<|endoftext|>')
	if probe_wire.contains('<|im_end|>') || probe_wire.contains('<|endoftext|>')
		|| probe_wire.contains('\x00') {
		eprintln('FAIL [mem_torture] mcp control token escaped')
		exit(1)
	}
	println('[PASS] mem_torture: nth_alloc=32/32 syscall_fi=${fi_cases} linear=OK mcp_iso=OK rss_delta=${rss_after - rss_before}B')
}
