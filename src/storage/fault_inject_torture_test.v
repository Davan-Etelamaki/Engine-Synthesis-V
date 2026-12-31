// Scope: Deterministic linker-wrapped syscall/OOM/FD-exhaustion fault-injection
// torture across real src/storage/ durable write, read, CDC, generation-pin, and
// RangeReadCache paths, sweeping every failure point 1..N with zero leaks.
module storage

import os
import storage.range_cache

#flag linux @VMODROOT/tools/mem_torture/fault_inject.c
#flag linux -I @VMODROOT/tools/mem_torture
#flag linux -Wl,--wrap=open -Wl,--wrap=openat -Wl,--wrap=pwrite -Wl,--wrap=fsync -Wl,--wrap=posix_memalign -Wl,--wrap=renameat2
#include <errno.h>
#include "fault_inject.h"

fn C.es_fi_reset()
fn C.es_fi_arm(kind i32, fail_at i32, err_code i32)
fn C.es_fi_disarm()
fn C.es_fi_call_count(kind i32) i32
fn C.es_fi_triggered_count() i32
fn C.es_fi_open_fd_count() i32

const sfi_posix_memalign = i32(2)
const sfi_open = i32(3)
const sfi_openat = i32(4)
const sfi_pwrite = i32(5)
const sfi_pwrite_short = i32(6)
const sfi_fsync = i32(7)
const sfi_renameat2 = i32(8)

fn sfi_err_for_kind(kind i32) i32 {
	return match kind {
		sfi_posix_memalign { i32(C.ENOMEM) }
		sfi_open, sfi_openat { i32(C.EMFILE) }
		sfi_pwrite, sfi_pwrite_short { i32(C.ENOSPC) }
		sfi_fsync { i32(C.EIO) }
		sfi_renameat2 { i32(C.EIO) }
		else { i32(C.EIO) }
	}
}

fn sfi_assert_clean_dir(dir string, label string) {
	entries := os.ls(dir) or { panic('${label}: ls failed: ${err}') }
	for e in entries {
		assert !e.ends_with('.tmp'), '${label}: leftover temp file ${e}'
	}
}

fn sfi_sweep_write(dir string, target string, kinds []i32, write_op fn (string) !, verify_v1 fn (string) !, label string) int {
	base_fds := int(C.es_fi_open_fd_count())
	mut cases := 0
	for kind in kinds {
		C.es_fi_reset()
		write_op(target) or { panic('${label}: baseline write failed for kind=${kind}: ${err}') }
		total := int(C.es_fi_call_count(kind))
		if total == 0 {
			continue
		}
		for k := 1; k <= total; k++ {
			C.es_fi_arm(kind, i32(k), sfi_err_for_kind(kind))
			mut failed := false
			write_op(target) or { failed = true }
			trig := int(C.es_fi_triggered_count())
			C.es_fi_disarm()
			assert trig == 1, '${label}: fault kind=${kind} k=${k} did not trigger'
			assert failed, '${label}: fault kind=${kind} k=${k} unexpectedly succeeded'
			verify_v1(target) or { panic('${label}: v1 corrupted on kind=${kind} k=${k}: ${err}') }
			sfi_assert_clean_dir(dir, '${label}_k${kind}_${k}')
			cur_fds := int(C.es_fi_open_fd_count())
			assert cur_fds == base_fds, '${label}: FD leak on kind=${kind} k=${k} (${cur_fds} != ${base_fds})'
			cases++
		}
	}
	return cases
}

fn test_storage_fault_inject_bf16_q4state_odir_ckpt_cdc_overwrites() {
	dir := os.join_path(os.temp_dir(), 'es_storage_fi_torture_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		C.es_fi_disarm()
		os.rmdir_all(dir) or {}
	}
	all_kinds := [sfi_posix_memalign, sfi_open, sfi_pwrite, sfi_pwrite_short, sfi_fsync, sfi_renameat2]
	mut total_cases := 0

	// 1. BF16 KV spill overwrite sweep.
	bf_path := os.join_path(dir, 'live.bf16kv')
	bf_vals := [f32(1.0), -2.0, 3.5, 0.5]
	bf_write := fn [bf_vals] (p string) ! {
		_ = write_bf16_kv_spill_atomic(p, 'm-fi', 'c-fi', 2, 2, bf_vals)!
	}
	bf_verify := fn [bf_vals] (p string) ! {
		got := read_bf16_kv_spill_verified(p, 'm-fi', 'c-fi')!
		assert got.fp32_values == bf_vals
	}
	bf_write(bf_path) or { panic(err) }
	total_cases += sfi_sweep_write(dir, bf_path, all_kinds, bf_write, bf_verify, 'bf16kv')

	// 2. Q4STATE3 vault overwrite sweep.
	q4_path := os.join_path(dir, 'live.q4state')
	q4_toks := [u32(11), 22, 33]
	q4_pay := 'q4state3-fault-injection-payload'.bytes()
	q4_write := fn [q4_toks, q4_pay] (p string) ! {
		write_q4state_vault(p, 'm-q4', 't-q4', 'rel-3', q4_toks, q4_pay)!
	}
	q4_verify := fn [q4_toks, q4_pay] (p string) ! {
		t, d := read_q4state_vault_checked(p, 'm-q4', 't-q4', 'rel-3')!
		assert t == q4_toks && d == q4_pay
	}
	q4_write(q4_path) or { panic(err) }
	total_cases += sfi_sweep_write(dir, q4_path, all_kinds, q4_write, q4_verify, 'q4state3')

	// 3. O_DIRECT snapshot overwrite sweep (includes posix_memalign OOM).
	od_path := os.join_path(dir, 'live.odir')
	od_pay := 'odirect-fault-injection-payload'.bytes()
	od_write := fn [od_pay] (p string) ! {
		_ = write_o_direct_snapshot_checked(p, od_pay)!
	}
	od_verify := fn [od_pay] (p string) ! {
		assert read_o_direct_snapshot_checked(p)! == od_pay
	}
	od_write(od_path) or { panic(err) }
	od_cases := sfi_sweep_write(dir, od_path, all_kinds, od_write, od_verify, 'odir')
	assert od_cases > 0
	total_cases += od_cases

	// 4. Cold session checkpoint overwrite sweep.
	ck_path := os.join_path(dir, 'live.ckpt')
	ck_spec := ColdSessionCkptSpec{
		model_fp:         'm-ck'
		session_id:       's-ck'
		num_layers:       1
		num_kv_heads:     2
		head_dim:         2
		seq_len:          1
		rope_layout:      .neox
		flags:            cold_ckpt_flag_bf16_gist
		max_decode_count: 64
	}
	ck_vals := [f32(1.0), -1.0, 2.0, -2.0]
	ck_write := fn [ck_spec, ck_vals] (p string) ! {
		_ = write_cold_session_ckpt_atomic(p, ck_spec, [u32(7)], ck_vals)!
	}
	ck_verify := fn [ck_spec, ck_vals] (p string) ! {
		got := read_cold_session_ckpt_verified(p, ck_spec)!
		assert got.kv_values == ck_vals
	}
	ck_write(ck_path) or { panic(err) }
	total_cases += sfi_sweep_write(dir, ck_path, all_kinds, ck_write, ck_verify, 'ckpt')

	// 5. CDC archive overwrite sweep.
	cdc_path := os.join_path(dir, 'live.cdc')
	cdc_cfg := CdcChunkConfig{
		min_bytes:              4096
		avg_bytes:              8192
		max_bytes:              16384
		max_decompressed_bytes: 1024 * 1024
	}
	cdc_data := []u8{len: 20000, init: u8(0x5a)}
	cdc_entries := [CdcArchiveEntry{
		name: 'group/item.bin'
		data: cdc_data
	}]
	cdc_write := fn [cdc_entries, cdc_cfg] (p string) ! {
		_ = write_cdc_archive_atomic(p, cdc_entries, cdc_cfg)!
	}
	cdc_verify := fn [cdc_cfg, cdc_data] (p string) ! {
		a := read_cdc_archive_verified(p, cdc_cfg)!
		assert a.extract_entry('group/item.bin')! == cdc_data
	}
	cdc_write(cdc_path) or { panic(err) }
	total_cases += sfi_sweep_write(dir, cdc_path, all_kinds, cdc_write, cdc_verify, 'cdc')

	assert total_cases >= 50, 'expected extensive real fault-injection coverage, got ${total_cases}'
}

fn test_storage_fault_inject_read_gen_pin_and_range_cache_rollback() {
	dir := os.join_path(os.temp_dir(), 'es_storage_fi_misc_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		C.es_fi_disarm()
		os.rmdir_all(dir) or {}
	}
	base_fds := int(C.es_fi_open_fd_count())

	// Read-path EMFILE / OOM fault injection must fail closed with zero FD leaks.
	od_path := os.join_path(dir, 'read.odir')
	_ = write_o_direct_snapshot_checked(od_path, 'read-path-bytes'.bytes()) or { panic(err) }
	C.es_fi_arm(sfi_open, 1, i32(C.EMFILE))
	mut r_open_err := false
	_ = read_o_direct_snapshot_checked(od_path) or {
		r_open_err = true
		[]u8{}
	}
	C.es_fi_disarm()
	assert r_open_err
	assert int(C.es_fi_open_fd_count()) == base_fds

	C.es_fi_arm(sfi_posix_memalign, 1, i32(C.ENOMEM))
	mut r_oom_err := false
	_ = read_o_direct_snapshot_checked(od_path) or {
		r_oom_err = true
		[]u8{}
	}
	C.es_fi_disarm()
	assert r_oom_err
	assert int(C.es_fi_open_fd_count()) == base_fds

	// SessionGenerationPin + gc_stale_generations under injected open/openat/pwrite/fsync faults.
	live_gen := 'gen_00000000000000aa'
	live_file := os.join_path(dir, '${live_gen}.bin')
	os.write_file(live_file, 'keep-me') or { panic(err) }
	for kind in [sfi_open, sfi_openat, sfi_pwrite, sfi_fsync] {
		C.es_fi_reset()
		mut p0 := acquire_session_generation_pin(dir, live_gen) or { panic(err) }
		total := int(C.es_fi_call_count(kind))
		p0.release() or { panic(err) }
		for k := 1; k <= total; k++ {
			C.es_fi_arm(kind, i32(k), sfi_err_for_kind(kind))
			mut pin_err := false
			mut maybe_pin := acquire_session_generation_pin(dir, live_gen) or {
				pin_err = true
				SessionGenerationPin{}
			}
			trig := int(C.es_fi_triggered_count())
			C.es_fi_disarm()
			assert trig == 1
			if kind == sfi_open && !pin_err {
				// Only the optional /proc/sys/kernel/random/boot_id read degrades to PID-only liveness.
				assert maybe_pin.boot_id == ''
			} else {
				assert pin_err, 'expected acquire_session_generation_pin error for kind=${kind} k=${k}'
			}
			if !maybe_pin.released {
				maybe_pin.release() or { panic(err) }
			}
			assert os.exists(live_file)
			assert int(C.es_fi_open_fd_count()) == base_fds
		}
	}

	// RangeReadCache.read_through fault injection at each missing gap 1..3.
	mut cache := range_cache.new_range_read_cache(range_cache.RangeCacheConfig{
		max_total_bytes:   4096
		max_spans_per_key: 16
	})
	cache.put('r1', 10, [u8(10), 11, 12, 13, 14]) or { panic(err) }
	cache.put('r1', 20, [u8(20), 21, 22, 23, 24]) or { panic(err) }
	mut oracle := []u8{len: 30}
	for i := 0; i < oracle.len; i++ {
		oracle[i] = u8(i)
	}
	for fail_gap := 1; fail_gap <= 3; fail_gap++ {
		mut counter := &FiRangeCounter{
			fail_at: fail_gap
		}
		mut failed := false
		_ = cache.read_through('r1', 0, 30, fn [oracle, mut counter] (s u64, e u64) ![]u8 {
			counter.calls++
			if counter.calls == counter.fail_at {
				return error('injected fetch failure at gap ${counter.calls}')
			}
			return oracle[int(s)..int(e)].clone()
		}) or {
			failed = true
			[]u8{}
		}
		assert failed
		// read_through retains already-fetched prefix gaps (no rollback on later gap error):
		// fail_gap=1 -> 10 B, fail_gap=2 -> 20 B (10 + [0,10)), fail_gap=3 -> 25 B (20 + [15,20)).
		expected_partial := if fail_gap == 1 {
			u64(10)
		} else if fail_gap == 2 {
			u64(20)
		} else {
			u64(25)
		}
		assert cache.stats().used_bytes == expected_partial
		// Explicit invalidation clears the partial prefix back to the original two spans.
		cache.invalidate_overlapping('r1', 0, 10)
		cache.invalidate_overlapping('r1', 15, 20)
		cache.invalidate_overlapping('r1', 25, 30)
		assert cache.stats().used_bytes == 10
	}
	full := cache.read_through('r1', 0, 30, fn [oracle] (s u64, e u64) ![]u8 {
		return oracle[int(s)..int(e)].clone()
	}) or { panic(err) }
	assert full == oracle
}

@[heap]
struct FiRangeCounter {
mut:
	calls   int
	fail_at int
}

fn test_storage_fault_inject_consecutive_fault_recovery() {
	dir := os.join_path(os.temp_dir(), 'es_storage_fi_consec_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		C.es_fi_disarm()
		os.rmdir_all(dir) or {}
	}
	base_fds := int(C.es_fi_open_fd_count())
	path := os.join_path(dir, 'consec.bf16kv')
	v1 := [f32(1.0), 2.0, -3.0, 4.0]
	v2 := [f32(5.0), -6.0, 7.0, -8.0]
	_ = write_bf16_kv_spill_atomic(path, 'm-c', 'c-c', 2, 2, v1) or { panic(err) }
	for kind in [sfi_open, sfi_pwrite, sfi_fsync, sfi_renameat2] {
		C.es_fi_arm(kind, 1, sfi_err_for_kind(kind))
		mut failed := false
		_ = write_bf16_kv_spill_atomic(path, 'm-c', 'c-c', 2, 2, v2) or {
			failed = true
			Bf16KvSpillMeta{}
		}
		C.es_fi_disarm()
		assert failed
		got := read_bf16_kv_spill_verified(path, 'm-c', 'c-c') or { panic(err) }
		assert got.fp32_values == v1
		sfi_assert_clean_dir(dir, 'consec_${kind}')
		assert int(C.es_fi_open_fd_count()) == base_fds
	}
	_ = write_bf16_kv_spill_atomic(path, 'm-c', 'c-c', 2, 2, v2) or { panic(err) }
	final_got := read_bf16_kv_spill_verified(path, 'm-c', 'c-c') or { panic(err) }
	assert final_got.fp32_values == v2
}
