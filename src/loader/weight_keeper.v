module loader

import crypto.sha256
import cuda
import encoding.binary
import os
import time

#flag -I @VMODROOT/src/loader
#include <fcntl.h>
#include <scm_rights_helper.h>
#include <sys/stat.h>

fn C.es_unix_listen(path &char) int
fn C.es_unix_connect(path &char) int
fn C.es_unix_accept(listen_fd int) int
fn C.es_set_recv_timeout_ms(fd int, timeout_ms int) int
fn C.es_check_peer_uid(fd int) int
fn C.es_scm_send_fd(sock_fd int, payload &u8, payload_len int, pass_fd int) int
fn C.es_scm_recv_fd(sock_fd int, out_payload &u8, max_payload int, out_fd &i32) int
fn C.read(fd int, buf voidptr, count u64) i64
fn C.write(fd int, buf voidptr, count u64) i64
fn C.pread(fd int, buf voidptr, count u64, offset i64) i64
fn C.fstat(fd int, buf &C.stat) int

const wk_file_safe_flags = C.O_RDONLY | C.O_NOFOLLOW | C.O_NONBLOCK | C.O_CLOEXEC
const wk_s_ifmt = u32(0o170000)
const wk_s_ifreg = u32(0o100000)
const wk_parallel_pread_chunk = u64(1024 * 1024)
const wk_parallel_pread_max_workers = 4

pub struct WeightShardStatSig {
pub:
	dev       u64
	ino       u64
	size      u64
	mtime_sec i64
	ctime_sec i64
}

fn weight_shard_stat_sig_fd(fd int) !WeightShardStatSig {
	mut st := C.stat{}
	if C.fstat(fd, &st) != 0 {
		return error('weight-keeper: fstat failed (errno=${C.errno})')
	}
	if (u32(st.st_mode) & wk_s_ifmt) != wk_s_ifreg {
		return error('weight-keeper: shard target is not a regular file')
	}
	if st.st_size < 0 || u64(st.st_size) > u64(0x7fffffffffffffff) {
		return error('weight-keeper: invalid shard size ${st.st_size}')
	}
	return WeightShardStatSig{
		dev:       u64(st.st_dev)
		ino:       u64(st.st_ino)
		size:      u64(st.st_size)
		mtime_sec: i64(st.st_mtime)
		ctime_sec: i64(st.st_ctime)
	}
}

fn pread_exact_wk(fd int, dst voidptr, length u64, offset u64) ! {
	mut done := u64(0)
	for done < length {
		rem := length - done
		n := C.pread(fd, unsafe { voidptr(u64(dst) + done) }, rem, i64(offset + done))
		if n < 0 {
			if C.errno == C.EINTR {
				continue
			}
			return error('weight-keeper: pread failed at off=${offset + done} (errno=${C.errno})')
		}
		if n == 0 {
			return error('weight-keeper: short pread EOF at off=${offset + done} (${done}/${length})')
		}
		done += u64(n)
	}
}

// pread_shard_bounded_parallel reads `[offset, offset+length)` from a regular shard
// using a bounded pool (<= 4 workers) of 1 MiB EINTR-safe pread calls.
pub fn pread_shard_bounded_parallel(path string, offset u64, length u64, max_workers int) ![]u8 {
	if length == 0 {
		return []u8{}
	}
	fd := C.open(&char(path.str), wk_file_safe_flags, u32(0))
	if fd < 0 {
		return error('weight-keeper: safe open failed for ${path} (errno=${C.errno})')
	}
	defer {
		if C.close(fd) != 0 {
			eprintln('[weight-keeper] WARN: close failed on ${path} (errno=${C.errno})')
		}
	}
	sig := weight_shard_stat_sig_fd(fd)!
	if offset > sig.size || length > sig.size - offset {
		return error('weight-keeper: read range [${offset}, +${length}) exceeds shard size ${sig.size}')
	}
	if length > u64(0x7fffffff) {
		return error('weight-keeper: read length ${length} exceeds host buffer limit')
	}
	mut out := []u8{len: int(length)}
	n_chunks := int((length + wk_parallel_pread_chunk - 1) / wk_parallel_pread_chunk)
	eff_workers := if max_workers <= 1 {
		1
	} else if max_workers > wk_parallel_pread_max_workers {
		wk_parallel_pread_max_workers
	} else {
		max_workers
	}
	if eff_workers == 1 || n_chunks == 1 {
		pread_exact_wk(fd, out.data, length, offset)!
	} else {
		work_ch := chan int{cap: n_chunks}
		err_ch := chan string{cap: n_chunks}
		for ci in 0 .. n_chunks {
			work_ch <- ci
		}
		work_ch.close()
		mut threads := []thread{cap: eff_workers}
		out_base := u64(out.data)
		for _ in 0 .. eff_workers {
			threads << spawn fn [fd, out_base, offset, length, work_ch, err_ch] () {
				for {
					ci := <-work_ch or { break }
					rel := u64(ci) * wk_parallel_pread_chunk
					rem := length - rel
					clen := if rem > wk_parallel_pread_chunk { wk_parallel_pread_chunk } else { rem }
					pread_exact_wk(fd, unsafe { voidptr(out_base + rel) }, clen, offset + rel) or {
						err_ch <- err.msg()
					}
				}
			}()
		}
		for t in threads {
			t.wait()
		}
		err_ch.close()
		if first_err := <-err_ch {
			return error(first_err)
		}
	}
	// Verify stat_sig remained settled across both single-chunk and parallel reads.
	sig_after := weight_shard_stat_sig_fd(fd)!
	if sig_after != sig {
		return error('weight-keeper: shard mutated during pread: ${path}')
	}
	return out
}

pub struct AttachedWeightArena {
pub:
	va          u64
	size        u64
	handle      u64
	fingerprint string
	num_tensors int
}

pub fn compute_model_weight_fingerprint(manifest ModelManifest, skip_embed_tokens bool) string {
	mut shard_idxs := []int{cap: manifest.shards.len}
	for si, s in manifest.shards {
		if s.path != manifest.ple_path {
			shard_idxs << si
		}
	}
	shard_idxs.sort_with_compare(fn [manifest] (a &int, b &int) int {
		pa := os.file_name(manifest.shards[*a].path)
		pb := os.file_name(manifest.shards[*b].path)
		if pa < pb {
			return -1
		}
		if pa > pb {
			return 1
		}
		return 0
	})
	mut h := sha256.new()
	wk_sha256_write(mut h, 'esv-wk-v2|layout_ver=2|skip_embed=${skip_embed_tokens}|'.bytes())
	for si in shard_idxs {
		s := manifest.shards[si]
		fsize := os.file_size(s.path)
		mut aligned_sum := u64(0)
		mut tcount := 0
		for name, tm in s.tensors {
			if tm.length == 0 {
				continue
			}
			if skip_embed_tokens && is_embed_tokens_tensor(name) {
				continue
			}
			if manifest.tensor_index.len > 0 {
				if loc := manifest.tensor_index[name] {
					if loc.shard_idx != si {
						continue
					}
				}
			}
			aligned_sum += align_up(tm.length, 256)
			tcount++
		}
		line := '${os.file_name(s.path)}:${fsize}:${s.data_offset}:${tcount}:${aligned_sum}\n'
		wk_sha256_write(mut h, line.bytes())
	}
	plan := plan_parallel_shard_preload(manifest, unsafe { nil }, 0, skip_embed_tokens, preload_chunk_bytes) or {
		wk_sha256_write(mut h, 'plan_err:${err.msg()}\n'.bytes())
		return h.sum([]).hex()
	}
	mut u64_buf := []u8{len: 8}
	binary.little_endian_put_u64(mut u64_buf, plan.total_bytes)
	wk_sha256_write(mut h, u64_buf)
	binary.little_endian_put_u64(mut u64_buf, plan.total_aligned)
	wk_sha256_write(mut h, u64_buf)
	binary.little_endian_put_u64(mut u64_buf, u64(plan.tensor_count))
	wk_sha256_write(mut h, u64_buf)
	binary.little_endian_put_u64(mut u64_buf, u64(plan.chunks.len))
	wk_sha256_write(mut h, u64_buf)
	for ch in plan.chunks {
		fname := os.file_name(ch.shard_path).bytes()
		binary.little_endian_put_u64(mut u64_buf, u64(fname.len))
		wk_sha256_write(mut h, u64_buf)
		wk_sha256_write(mut h, fname)
		binary.little_endian_put_u64(mut u64_buf, ch.file_start)
		wk_sha256_write(mut h, u64_buf)
		binary.little_endian_put_u64(mut u64_buf, ch.file_len)
		wk_sha256_write(mut h, u64_buf)
		binary.little_endian_put_u64(mut u64_buf, u64(ch.gpu_dst))
		wk_sha256_write(mut h, u64_buf)
		binary.little_endian_put_u64(mut u64_buf, ch.gpu_len)
		wk_sha256_write(mut h, u64_buf)
		binary.little_endian_put_u64(mut u64_buf, u64(ch.slices.len))
		wk_sha256_write(mut h, u64_buf)
		for sl in ch.slices {
			sname := sl.name.bytes()
			binary.little_endian_put_u64(mut u64_buf, u64(sname.len))
			wk_sha256_write(mut h, u64_buf)
			wk_sha256_write(mut h, sname)
			binary.little_endian_put_u64(mut u64_buf, sl.file_off)
			wk_sha256_write(mut h, u64_buf)
			binary.little_endian_put_u64(mut u64_buf, sl.length)
			wk_sha256_write(mut h, u64_buf)
			binary.little_endian_put_u64(mut u64_buf, sl.rel_dst_off)
			wk_sha256_write(mut h, u64_buf)
			wk_sha256_write(mut h, [if sl.is_bf16 { u8(1) } else { u8(0) }])
		}
	}
	return h.sum([]).hex()
}

fn wk_sha256_write(mut h sha256.Digest, data []u8) {
	h.write(data) or {
		eprintln('[weight_keeper] WARN: sha256.write failed: ${err}')
	}
}

pub fn scm_send_fd(sock_fd int, payload []u8, pass_fd int) ! {
	if sock_fd < 0 || pass_fd < 0 || payload.len == 0 {
		return error('scm_send_fd: invalid args (sock=${sock_fd} fd=${pass_fd} len=${payload.len})')
	}
	rc := C.es_scm_send_fd(sock_fd, payload.data, payload.len, pass_fd)
	if rc != 0 {
		return error('es_scm_send_fd failed: rc=${rc}')
	}
}

pub fn scm_recv_fd(sock_fd int, max_payload int) !([]u8, int) {
	if sock_fd < 0 || max_payload <= 0 {
		return error('scm_recv_fd: invalid args (sock=${sock_fd} max=${max_payload})')
	}
	mut buf := []u8{len: max_payload}
	mut fd := i32(-1)
	n := C.es_scm_recv_fd(sock_fd, buf.data, max_payload, &fd)
	if n < 0 {
		return error('es_scm_recv_fd failed: rc=${n}')
	}
	if n == 0 {
		return []u8{}, -1
	}
	return buf[..n].clone(), int(fd)
}

const wk_fp_mismatch_marker = 'FP_MISMATCH'

fn read_exact_fd(fd int, count int) ![]u8 {
	mut out := []u8{len: count}
	mut got := 0
	for got < count {
		n := C.read(fd, unsafe { voidptr(u64(out.data) + u64(got)) }, u64(count - got))
		if n <= 0 {
			return error('short read on sock fd: got=${got}/${count}')
		}
		got += int(n)
	}
	return out
}

fn write_exact_fd(fd int, data []u8) ! {
	mut sent := 0
	for sent < data.len {
		n := C.write(fd, unsafe { voidptr(u64(data.data) + u64(sent)) }, u64(data.len - sent))
		if n <= 0 {
			return error('short write on sock fd: sent=${sent}/${data.len}')
		}
		sent += int(n)
	}
}

// compute_model_weight_fingerprint_v2 computes a SHA-256 fingerprint binding
// layout metadata, per-shard stat signature (dev, ino, size, mtime_sec, ctime_sec),
// and a bounded 64 KiB prefix sample from each shard's tensor data region.
pub fn compute_model_weight_fingerprint_v2(manifest ModelManifest, skip_embed_tokens bool) string {
	base_fp := compute_model_weight_fingerprint(manifest, skip_embed_tokens)
	mut h := sha256.new()
	wk_sha256_write(mut h, 'WK02|base=${base_fp}|dir=${os.real_path(manifest.dir)}|'.bytes())
	mut shard_idxs := []int{cap: manifest.shards.len}
	for si, s in manifest.shards {
		if s.path != manifest.ple_path {
			shard_idxs << si
		}
	}
	shard_idxs.sort_with_compare(fn [manifest] (a &int, b &int) int {
		pa := os.file_name(manifest.shards[*a].path)
		pb := os.file_name(manifest.shards[*b].path)
		if pa < pb {
			return -1
		}
		if pa > pb {
			return 1
		}
		return 0
	})
	for si in shard_idxs {
		s := manifest.shards[si]
		rpath := os.real_path(s.path)
		fd := C.open(&char(rpath.str), wk_file_safe_flags, u32(0))
		if fd < 0 {
			wk_sha256_write(mut h, '${rpath}:open_err=${C.errno}|'.bytes())
			continue
		}
		sig := weight_shard_stat_sig_fd(fd) or {
			if C.close(fd) != 0 {
				eprintln('[weight-keeper] WARN: close failed on ${rpath} (errno=${C.errno})')
			}
			wk_sha256_write(mut h, '${rpath}:stat_err=${err.msg()}|'.bytes())
			continue
		}
		wk_sha256_write(mut h, '${rpath}:${sig.dev}:${sig.ino}:${sig.size}:${sig.mtime_sec}:${sig.ctime_sec}:${s.data_offset}|'.bytes())
		// Include a bounded 64 KiB sample from the start of tensor data via pread.
		if s.data_offset < sig.size {
			avail := sig.size - s.data_offset
			sample_len := if avail > u64(65536) { u64(65536) } else { avail }
			if sample := pread_shard_bounded_parallel(rpath, s.data_offset, sample_len, 2) {
				wk_sha256_write(mut h, sample)
			} else {
				wk_sha256_write(mut h, 'sample_err:${err.msg()}|'.bytes())
			}
		}
		if C.close(fd) != 0 {
			eprintln('[weight-keeper] WARN: close failed on ${rpath} (errno=${C.errno})')
		}
	}
	return h.sum([]).hex()
}

pub fn try_attach_weight_keeper(sock_path string, manifest ModelManifest, skip_embed_tokens bool) !AttachedWeightArena {
	if sock_path.len == 0 {
		return error('weight-keeper socket path is empty')
	}
	if !cuda.is_cuda_enabled() || !cuda.vmm_available() {
		return error('CUDA VMM unavailable for weight-keeper attach')
	}
	// Ensure CUDA runtime primary context is initialized before Driver VMM calls.
	free_b, total_b := cuda.mem_info_bytes() or {
		return error('weight_keeper: mem_info_bytes failed: ${err}')
	}
	if total_b == 0 || free_b > total_b {
		return error('weight_keeper: mem_info_bytes returned invalid memory range (free=${free_b} total=${total_b})')
	}
	fp := compute_model_weight_fingerprint_v2(manifest, skip_embed_tokens)
	// Fail closed on WK02 fingerprint (stat signature + 64 KiB prefix sample); never downgrade to v1.
	cfd := C.es_unix_connect(sock_path.str)
	if cfd < 0 {
		return error('weight-keeper connect(${sock_path}) failed: rc=${cfd}')
	}
	if C.es_set_recv_timeout_ms(cfd, 5000) != 0 {
		C.close(cfd)
		return error('weight-keeper failed to set socket recv timeout on client fd')
	}
	if C.es_check_peer_uid(cfd) != 0 {
		C.close(cfd)
		return error('weight-keeper rejected peer with mismatched UID')
	}
	write_exact_fd(cfd, fp.bytes()) or {
		C.close(cfd)
		return error('weight-keeper write failed: ${err}')
	}
	hdr_bytes, passed_fd := scm_recv_fd(cfd, 128) or {
		C.close(cfd)
		return error('weight-keeper recv failed: ${err}')
	}
	C.close(cfd)
	if passed_fd < 0 {
		return error('weight-keeper rejected v2 fingerprint (v1 downgrade forbidden, hdr_len=${hdr_bytes.len})')
	}
	defer {
		C.close(passed_fd)
	}
	wk := decode_scm_rights_header(hdr_bytes, passed_fd)!
	if wk.model_fingerprint != fp {
		return error('weight-keeper fingerprint mismatch: got ${wk.model_fingerprint[..12]} want ${fp[..12]}')
	}
	gran := cuda.vmm_alloc_granularity(0)!
	map_sz := align_up(wk.total_bytes, gran)
	handle := cuda.vmm_import_posix_fd(passed_fd)!
	va := cuda.vmm_reserve_va(map_sz, gran) or {
		rc_rel := cuda.vmm_release_physical(handle)
		if rc_rel != 0 {
			eprintln('[weight-keeper] vmm_release_physical failed during attach rollback: rc=${rc_rel}')
			return error('weight_keeper: vmm_release_physical failed: rc=${rc_rel} (after vmm_reserve_va: ${err})')
		}
		return err
	}
	rc_map := cuda.vmm_map_chunk(va, map_sz, handle, 0)
	if rc_map != 0 {
		rc_free := cuda.vmm_free_va(va, map_sz)
		if rc_free != 0 {
			eprintln('[weight-keeper] vmm_free_va failed during attach rollback: rc=${rc_free}')
		}
		rc_rel := cuda.vmm_release_physical(handle)
		if rc_rel != 0 {
			eprintln('[weight-keeper] vmm_release_physical failed during attach rollback: rc=${rc_rel}')
		}
		if rc_free != 0 || rc_rel != 0 {
			return error('weight_keeper: vmm_map_chunk failed: rc=${rc_map} (rollback errors: vmm_free_va rc=${rc_free}, vmm_release_physical rc=${rc_rel})')
		}
		return error('vmm_map_chunk(weight-keeper) failed: rc=${rc_map}')
	}
	return AttachedWeightArena{
		va:          va
		size:        map_sz
		handle:      handle
		fingerprint: fp
		num_tensors: wk.num_tensors
	}
}

struct WeightKeeperPreloadResult {
	fp          string
	alloc_sz    u64
	phys_handle u64
	va          u64
	n_tensors   int
	vmm_fd      int
}

// preload_weight_keeper_vmm runs manifest load, preload planning, and parallel
// DMA transfer in a dedicated frame so large host maps (manifest, dry_plan,
// ShardLoader, StreamPair) are cleaned up and dropped before entering the
// long-lived accept loop.
fn preload_weight_keeper_vmm(model_dir string, skip_embed_tokens bool) !WeightKeeperPreloadResult {
	manifest := load_model_manifest(model_dir)!
	fp := compute_model_weight_fingerprint_v2(manifest, skip_embed_tokens)

	// Plan exact aligned GPU weight bytes needed (deterministic layout).
	dry_plan := plan_parallel_shard_preload(manifest, unsafe { nil }, 0, skip_embed_tokens, preload_chunk_bytes)!
	if dry_plan.total_aligned == 0 {
		return error('weight-keeper: model has 0 GPU weight bytes in ${model_dir}')
	}
	gran := cuda.vmm_alloc_granularity(0)!
	alloc_sz := align_up(dry_plan.total_aligned, gran)

	phys_handle := cuda.vmm_create_physical_shareable(alloc_sz, 0)!
	va := cuda.vmm_reserve_va(alloc_sz, gran) or {
		rc_rel := cuda.vmm_release_physical(phys_handle)
		if rc_rel != 0 {
			eprintln('[weight-keeper] vmm_release_physical failed during rollback: rc=${rc_rel}')
			return error('weight_keeper: vmm_release_physical failed: rc=${rc_rel} (after vmm_reserve_va: ${err})')
		}
		return err
	}
	rc_map := cuda.vmm_map_chunk(va, alloc_sz, phys_handle, 0)
	if rc_map != 0 {
		rc_free := cuda.vmm_free_va(va, alloc_sz)
		if rc_free != 0 {
			eprintln('[weight-keeper] vmm_free_va failed during rollback: rc=${rc_free}')
		}
		rc_rel := cuda.vmm_release_physical(phys_handle)
		if rc_rel != 0 {
			eprintln('[weight-keeper] vmm_release_physical failed during rollback: rc=${rc_rel}')
		}
		if rc_free != 0 || rc_rel != 0 {
			return error('weight_keeper: vmm_map_chunk failed: rc=${rc_map} (rollback errors: vmm_free_va rc=${rc_free}, vmm_release_physical rc=${rc_rel})')
		}
		return error('weight-keeper vmm_map_chunk failed: rc=${rc_map}')
	}
	mut ok := false
	defer {
		if !ok {
			rc_unmap := cuda.vmm_unmap_chunk(va, alloc_sz)
			if rc_unmap != 0 {
				eprintln('[weight-keeper] vmm_unmap_chunk failed during rollback: rc=${rc_unmap}')
			}
			rc_rel := cuda.vmm_release_physical(phys_handle)
			if rc_rel != 0 {
				eprintln('[weight-keeper] vmm_release_physical failed during rollback: rc=${rc_rel}')
			}
			rc_free := cuda.vmm_free_va(va, alloc_sz)
			if rc_free != 0 {
				eprintln('[weight-keeper] vmm_free_va failed during rollback: rc=${rc_free}')
			}
		}
	}

	// Build a minimal DeviceArena wrapping the shareable VMM weights region and preload in parallel.
	mut arena_plan := new_arena_allocator(alloc_sz)
	_ = arena_plan.reserve('weights', alloc_sz)!
	mut reg_ptrs := map[string]voidptr{}
	reg_ptrs['weights'] = unsafe { voidptr(va) }
	dev_arena := DeviceArena{
		plan:        arena_plan
		dry_run:     false
		region_ptrs: reg_ptrs
	}
	mut sl := new_shard_loader(manifest, &dev_arena, false)
	mut streams := cuda.new_stream_pair()
	defer {
		streams.destroy()
		sl.cleanup()
	}
	n_tensors := sl.preload_shards_parallel(&streams, skip_embed_tokens)!
	vmm_fd := cuda.vmm_export_posix_fd(phys_handle)!
	ok = true
	return WeightKeeperPreloadResult{
		fp:          fp
		alloc_sz:    alloc_sz
		phys_handle: phys_handle
		va:          va
		n_tensors:   n_tensors
		vmm_fd:      vmm_fd
	}
}

pub fn run_weight_keeper_daemon(sock_path string, model_dir string, skip_embed_tokens bool) ! {
	if sock_path.len == 0 {
		return error('weight-keeper requires --weight-keeper-sock <path>')
	}
	if model_dir.len == 0 {
		return error('weight-keeper requires --model-dir <dir>')
	}
	if !cuda.is_cuda_enabled() || !cuda.vmm_available() {
		return error('weight-keeper requires CUDA VMM support')
	}
	// Ensure CUDA runtime primary context is initialized before Driver VMM calls.
	free_b, total_b := cuda.mem_info_bytes() or {
		return error('weight_keeper: mem_info_bytes failed: ${err}')
	}
	if total_b == 0 || free_b > total_b {
		return error('weight_keeper: mem_info_bytes returned invalid memory range (free=${free_b} total=${total_b})')
	}
	t0 := time.sys_mono_now()
	res := preload_weight_keeper_vmm(model_dir, skip_embed_tokens)!
	fp := res.fp
	alloc_sz := res.alloc_sz
	phys_handle := res.phys_handle
	va := res.va
	n_tensors := res.n_tensors
	vmm_fd := res.vmm_fd
	defer {
		C.close(vmm_fd)
		rc_unmap := cuda.vmm_unmap_chunk(va, alloc_sz)
		if rc_unmap != 0 {
			eprintln('[weight-keeper] vmm_unmap_chunk failed during cleanup: rc=${rc_unmap}')
		}
		rc_rel := cuda.vmm_release_physical(phys_handle)
		if rc_rel != 0 {
			eprintln('[weight-keeper] vmm_release_physical failed during cleanup: rc=${rc_rel}')
		}
		rc_free := cuda.vmm_free_va(va, alloc_sz)
		if rc_free != 0 {
			eprintln('[weight-keeper] vmm_free_va failed during cleanup: rc=${rc_free}')
		}
	}

	lfd := C.es_unix_listen(sock_path.str)
	if lfd < 0 {
		return error('weight-keeper listen(${sock_path}) failed: rc=${lfd}')
	}
	defer {
		if C.close(lfd) != 0 {
			eprintln('[weight-keeper] WARN: close failed on listen fd (errno=${C.errno})')
		}
		os.rm(sock_path) or {
			eprintln('[weight-keeper] WARN: failed to remove socket ${sock_path}: ${err}')
		}
	}

	wk_hdr := WeightKeeperHandle{
		model_fingerprint: fp
		vmm_fd:            vmm_fd
		total_bytes:       alloc_sz
		num_tensors:       n_tensors
		generation:        1
	}
	mut registry := new_weight_keeper_registry()
	registry.register_handle(wk_hdr)!
	defer {
		_ = registry.release_handle(fp)
	}
	elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
	gib := f64(alloc_sz) / (1024.0 * 1024.0 * 1024.0)
	println('[weight-keeper] ready sock=${sock_path} fp=${fp[..12]} tensors=${n_tensors} bytes=${gib:.2f} GiB boot_ms=${elapsed_ms:.0f}')
	os.flush()

	for {
		cfd := C.es_unix_accept(lfd)
		if cfd < 0 {
			continue
		}
		if C.es_check_peer_uid(cfd) != 0 {
			eprintln('[weight-keeper] rejected peer with mismatched UID')
			C.close(cfd)
			continue
		}
		if C.es_set_recv_timeout_ms(cfd, 5000) != 0 {
			eprintln('[weight-keeper] failed to set socket recv timeout on client fd=${cfd}')
			C.close(cfd)
			continue
		}
		req_fp_bytes := read_exact_fd(cfd, 64) or {
			C.close(cfd)
			continue
		}
		req_fp := req_fp_bytes.bytestr()
		if warm := registry.acquire_warm(req_fp) {
			warm_hdr := encode_scm_rights_header(warm)
			scm_send_fd(cfd, warm_hdr, warm.vmm_fd) or {
				eprintln('[weight-keeper] scm_send_fd failed: ${err}')
			}
			println('[weight-keeper] served warm VRAM handle fp=${warm.model_fingerprint[..12]} (${gib:.2f} GiB) hits=${registry.hits}')
			os.flush()
		} else {
			eprintln('[weight-keeper] rejected mismatched fp=${req_fp[..12]} (resident=${fp[..12]}) misses=${registry.misses}')
			write_exact_fd(cfd, '${wk_fp_mismatch_marker}\n'.bytes()) or {
				eprintln('[weight-keeper] failed to send mismatch marker: ${err}')
			}
		}
		C.close(cfd)
	}
}
