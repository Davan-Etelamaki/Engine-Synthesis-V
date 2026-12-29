// Scope: End-to-end 3-tier KV offload composition across VRAM, RAM, and NVMe DiskTier.
// Targets: full spill/promote round-trip and single-byte disk corruption sabotage test.
// Invariants: bit-exact payload restoration on clean reads and loud rejection of any corrupted disk page.
module integration

import config
import draft.store
import kv.core as kv_core
import os
import scheduler.core as sched_core
import storage

const mp2_page_payload_bytes = 512 * 1024 // 512 KiB per mock GPU KV page (2 pages == 1 MiB RAM budget)

@[heap]
struct Mp2MockGpuBacking {
mut:
	vram_pages      map[int][]u8
	export_calls    int
	import_calls    int
	imported_pids   []int
	imported_by_pid map[int][]u8
	restore_calls   int
}

fn mp2_tmp_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'esv_mp2_${tag}_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic('mkdir failed: ${err}') }
	return dir
}

// FNV-1a 64-bit over raw page token bytes (matches PageTable.append_tokens_kv LE u32 encoding).
fn mp2_bytes_seed(raw []u8) u64 {
	mut h := u64(0xcbf29ce484222325)
	for b in raw {
		h ^= u64(b)
		h *= u64(0x100000001b3)
	}
	return if h == 0 { u64(0x9e3779b97f4a7c15) } else { h }
}

fn mp2_tokens_seed(toks []u32) u64 {
	mut raw := []u8{cap: toks.len * 4}
	for tok in toks {
		raw << u8(tok & 0xff)
		raw << u8((tok >> 8) & 0xff)
		raw << u8((tok >> 16) & 0xff)
		raw << u8((tok >> 24) & 0xff)
	}
	return mp2_bytes_seed(raw)
}

// Deterministic, distinct 512 KiB KV page payload derived solely from the page's token seed.
fn mp2_make_kv_payload(seed u64, size int) []u8 {
	mut buf := []u8{len: size}
	mut state := seed ^ u64(0x9e3779b97f4a7c15)
	for i := 0; i < size; i++ {
		state ^= state >> 12
		state ^= state << 25
		state ^= state >> 27
		v := (state * u64(0x2545f4914f6cdd1d)) >> 56
		buf[i] = u8(v)
	}
	// Stamp header/tail markers so any 1-byte shift or mix-up is immediately obvious.
	if size >= 16 {
		buf[0] = u8(seed & 0xff)
		buf[1] = u8((seed >> 8) & 0xff)
		buf[2] = u8((seed >> 16) & 0xff)
		buf[3] = 0xa5
		buf[size - 1] = u8((seed >> 24) & 0xff)
	}
	return buf
}

fn mp2_make_prompt(prefix_id int, prefix_len int, tail_tok u32) ([]u32, []u32) {
	mut prefix := []u32{cap: prefix_len}
	base := u32(1000 + prefix_id * 100)
	for i := 0; i < prefix_len; i++ {
		prefix << base + u32(i)
	}
	mut prompt := prefix.clone()
	prompt << tail_tok
	return prefix, prompt
}

fn mp2_run_until_idle(mut sched sched_core.Scheduler, label string) {
	for _ in 0 .. 40 {
		_ = sched.step_batch() or { panic('${label} step_batch failed: ${err}') }
		if sched.jobs.len == 0 {
			return
		}
	}
	panic('${label} did not finish within 40 steps (remaining jobs=${sched.jobs.len})')
}

fn mp2_attach_hooks(mut sched sched_core.Scheduler, mut pt kv_core.PageTable, mut mock Mp2MockGpuBacking, max_milestone_slots int) {
	mut pt_ptr := &pt
	sched.set_kv_page_io_hooks(
		fn [mut mock, mut pt_ptr] (pid int) ![]u8 {
			mock.export_calls++
			if data := mock.vram_pages[pid] {
				out := data.clone()
				// Remove from mock GPU VRAM to prove the page truly left VRAM and can
				// only be recovered via RAM or NVMe DiskTier restore through imp_fn.
				mock.vram_pages.delete(pid)
				return out
			}
			if pid >= 0 && pid < pt_ptr.pages.len && pt_ptr.pages[pid].data.len > 0 {
				seed := mp2_bytes_seed(pt_ptr.pages[pid].data)
				return mp2_make_kv_payload(seed, mp2_page_payload_bytes)
			}
			return error('mock GPU VRAM page ${pid} missing on export')
		},
		fn [mut mock, mut pt_ptr] (pid int, data []u8) ! {
			mock.import_calls++
			mock.imported_pids << pid
			mock.imported_by_pid[pid] = data.clone()
			mock.vram_pages[pid] = data.clone()
			if pid >= 0 && pid < pt_ptr.pages.len {
				pt_ptr.pages[pid].data = data.clone()
			}
		},
	)

	gdn_sz := u64(32)
	ple_sz := u64(16)
	mut gdn_pattern := []u8{len: int(gdn_sz)}
	for i := 0; i < int(gdn_sz); i++ {
		gdn_pattern[i] = u8(0x40 + i)
	}
	mut ple_pattern := []u8{len: int(ple_sz)}
	for i := 0; i < int(ple_sz); i++ {
		ple_pattern[i] = u8(0x80 + i)
	}
	sched.set_milestone_hooks(
		fn [gdn_pattern, ple_pattern] (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			_ = slot
			if gdn_dst != unsafe { nil } {
				unsafe { C.memcpy(gdn_dst, gdn_pattern.data, gdn_pattern.len) }
			}
			if ple_dst != unsafe { nil } {
				unsafe { C.memcpy(ple_dst, ple_pattern.data, ple_pattern.len) }
			}
			return [i64(11), i64(22)], 3
		},
		fn [mut mock] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
			_ = slot
			_ = gdn_src
			_ = ple_src
			_ = hist
			_ = photon_len
			mock.restore_calls++
		},
		max_milestone_slots,
		gdn_sz,
		ple_sz,
	)
}

fn mp2_flip_single_byte_in_file(path string, byte_offset u64) ! {
	mut f := os.open_file(path, 'r+')!
	defer {
		f.close()
	}
	mut one := []u8{len: 1}
	n := f.read_bytes_into(byte_offset, mut one)!
	if n != 1 {
		return error('failed to read 1 byte at offset ${byte_offset} in ${path}')
	}
	one[0] ^= u8(0x01)
	written := f.write_to(byte_offset, one)!
	if written != 1 {
		return error('failed to write 1 corrupted byte at offset ${byte_offset} in ${path}')
	}
	f.flush()
}

fn mp2_run_prefix(mut sched sched_core.Scheduler, mut expected_by_prefix map[int][][]u8, mut hashes_by_prefix map[int][]u64, mut prefixes map[int][]u32, idx int, page_size int, prefix_len int) {
	pref, prompt := mp2_make_prompt(idx, prefix_len, u32(90000 + idx))
	prefixes[idx] = pref
	chashes := kv_core.compute_block_chained_hashes_salted(pref, page_size, 0)
	assert chashes.len == 2
	hashes_by_prefix[idx] = chashes

	p0 := mp2_make_kv_payload(mp2_tokens_seed(pref[0..page_size]), mp2_page_payload_bytes)
	p1 := mp2_make_kv_payload(mp2_tokens_seed(pref[page_size..prefix_len]), mp2_page_payload_bytes)
	assert p0 != p1
	expected_by_prefix[idx] = [p0, p1]

	_ := sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 1
	}) or { panic('submit prefix ${idx} failed: ${err}') }
	mp2_run_until_idle(mut sched, 'prefix_${idx}')
}

// ============================================================================
// Proof 1, 2, 3: End-to-End 3-Tier KV Offload (VRAM -> RAM -> NVMe DiskTier)
//                and Bit-Exact Prefix Cache Hit & Restore (RAM -> VRAM & NVMe -> VRAM)
// ============================================================================

fn test_kv_tier_composition_vram_to_ram_to_disk_and_bit_exact_restore() {
	tmp_dir := mp2_tmp_dir('3tier_e2e')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	pool_pages := 6
	page_size := 4
	prefix_len := 8 // 2 full KV pages per prefix

	cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:                   2
		page_size:                        page_size
		chunk_size:                       32
		draft_tokens:                     0
		mtp_draft_tokens:                 0
		uniprefill_keep_ratio:            1.0
		recurrent_checkpoint_interval_pp: page_size
	})

	mut disk := storage.new_disk_tier(tmp_dir, 16)
	defer {
		disk.close_all()
	}
	mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	pt.attach_disk_tier(&disk)
	pt.set_ram_budget_mb(1) // 1 MiB == 2 * 512 KiB pages before RAM overflows to DiskTier
	assert pt.max_ram_bytes == u64(1024 * 1024)

	mut st := store.new_mmap_store('', 1024)
	mut sched := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	sched.set_dry_run_accept_cap(0)
	sched.gdn_milestones.attach_disk_tier(&disk)

	mut mock := &Mp2MockGpuBacking{
		vram_pages:      map[int][]u8{}
		imported_by_pid: map[int][]u8{}
	}
	mp2_attach_hooks(mut sched, mut pt, mut mock, 16)

	// Track expected bit-exact 512 KiB payloads by prefix index (each prefix has 2 pages).
	mut expected_by_prefix := map[int][][]u8{}
	mut hashes_by_prefix := map[int][]u64{}
	mut prefixes := map[int][]u32{}

	// ------------------------------------------------------------------------
	// Phase 1: Fill VRAM (4 of 6 pages used by Prefixes 1 & 2; no eviction yet)
	// ------------------------------------------------------------------------
	mp2_run_prefix(mut sched, mut expected_by_prefix, mut hashes_by_prefix, mut prefixes,
		1, page_size, prefix_len)
	mp2_run_prefix(mut sched, mut expected_by_prefix, mut hashes_by_prefix, mut prefixes,
		2, page_size, prefix_len)
	assert pt.ram_pages.len == 0, 'expected 0 RAM pages before VRAM overflow, got ${pt.ram_pages.len}'
	assert pt.ram_bytes_used == 0
	assert pt.disk_pages.len == 0
	assert disk.stats().used_bytes == 0

	// ------------------------------------------------------------------------
	// Phase 2 (PROVE #1): VRAM -> RAM Automatic Offload on VRAM Pressure
	// Submitting Prefix 3 overflows the 6-page VRAM pool. ensure_free_pages
	// automatically evicts LRU pages VRAM -> RAM while staying within the 1 MiB
	// RAM budget (so DiskTier remains at 0 bytes!).
	// ------------------------------------------------------------------------
	mp2_run_prefix(mut sched, mut expected_by_prefix, mut hashes_by_prefix, mut prefixes,
		3, page_size, prefix_len)
	assert mock.export_calls >= 1, 'expected export hook to fire on VRAM overflow'
	assert pt.ram_pages.len > 0, 'expected VRAM -> RAM offload (ram_pages.len > 0), got ${pt.ram_pages.len}'
	assert pt.ram_pages.len <= 2, 'expected <= 2 pages in 1 MiB RAM budget, got ${pt.ram_pages.len}'
	assert pt.ram_bytes_used == u64(pt.ram_pages.len) * u64(mp2_page_payload_bytes)
	assert pt.ram_bytes_used <= pt.max_ram_bytes
	assert pt.disk_pages.len == 0, 'expected 0 DiskTier pages before RAM budget fills, got ${pt.disk_pages.len}'
	assert disk.stats().used_bytes == 0, 'expected 0 DiskTier bytes before RAM fills, got ${disk.stats().used_bytes}'

	// ------------------------------------------------------------------------
	// Phase 3 (PROVE #2): RAM -> NVMe DiskTier Spill on RAM Pressure
	// Submitting Prefix 4 evicts more LRU pages from VRAM -> RAM, exceeding the
	// 1 MiB RAM budget and automatically spilling oldest RAM pages to DiskTier.
	// ------------------------------------------------------------------------
	mp2_run_prefix(mut sched, mut expected_by_prefix, mut hashes_by_prefix, mut prefixes,
		4, page_size, prefix_len)
	assert pt.disk_pages.len > 0, 'expected RAM -> DiskTier spill (disk_pages.len > 0), got ${pt.disk_pages.len}'
	assert disk.writes > 0, 'expected disk.writes > 0 after RAM overflow'
	assert disk.stats().used_bytes > 0, 'expected disk used_bytes > 0 after RAM overflow'
	assert pt.ram_bytes_used <= pt.max_ram_bytes, 'RAM usage ${pt.ram_bytes_used} exceeded budget ${pt.max_ram_bytes}'

	// Verify bit-exact payload on NVMe DiskTier for every spilled page of Prefix 1.
	p1_hashes := hashes_by_prefix[1]
	p1_expected := expected_by_prefix[1]
	mut p1_spilled_count := 0
	for i, h in p1_hashes {
		if h in pt.disk_pages {
			p1_spilled_count++
			on_disk := disk.read_page(h) or {
				panic('failed to read spilled prefix 1 page ${i} from DiskTier: ${err}')
			}
			assert on_disk.len == mp2_page_payload_bytes
			assert on_disk == p1_expected[i], 'bit mismatch on DiskTier for prefix 1 page ${i}'
		}
	}
	assert p1_spilled_count >= 1, 'expected at least 1 page of LRU prefix 1 to spill to DiskTier'

	// Identify one prefix evicted to RAM (and not on disk) and one prefix spilled to NVMe DiskTier.
	mut ram_target := -1
	mut disk_target := -1
	for idx in [1, 2, 3] {
		hs := hashes_by_prefix[idx]
		mut in_ram := 0
		mut in_disk := 0
		for h in hs {
			if h in pt.ram_pages {
				in_ram++
			}
			if h in pt.disk_pages {
				in_disk++
			}
		}
		if in_ram > 0 && in_disk == 0 && ram_target < 0 {
			ram_target = idx
		}
		if in_disk > 0 && disk_target < 0 {
			disk_target = idx
		}
	}
	assert ram_target > 0, 'expected a prefix evicted to RAM (ram_pages=${pt.ram_pages.len}, disk_pages=${pt.disk_pages.len})'
	assert disk_target > 0, 'expected a prefix spilled to DiskTier (ram_pages=${pt.ram_pages.len}, disk_pages=${pt.disk_pages.len})'

	// ------------------------------------------------------------------------
	// Phase 4a (PROVE #3a): RAM -> VRAM Prefix Cache Hit & Bit-Exact Restore
	// ------------------------------------------------------------------------
	ram_hits_before := pt.prefix_ram_hits
	radix_hits_before_ram := sched.radix_prefix_hits
	imports_before_ram := mock.import_calls
	mock.imported_by_pid.clear()

	mut ram_re_prompt := prefixes[ram_target].clone()
	ram_re_prompt << u32(95001)
	jid_ram := sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  ram_re_prompt
		max_new_tokens: 1
	}) or { panic('RAM-restore submit failed: ${err}') }

	assert pt.prefix_ram_hits > ram_hits_before, 'expected prefix_ram_hits to increment (before=${ram_hits_before}, after=${pt.prefix_ram_hits})'
	assert sched.radix_prefix_hits == radix_hits_before_ram + 1
	assert mock.import_calls > imports_before_ram, 'expected imp_fn to be called on RAM -> VRAM restore'

	ram_pids := pt.seq_pages[jid_ram] or { panic('missing seq_pages for RAM-restored job ${jid_ram}') }
	assert ram_pids.len == 2
	for i := 0; i < 2; i++ {
		pid := ram_pids[i]
		got := mock.imported_by_pid[pid] or {
			// If one of the 2 pages was still resident in VRAM, skip imported_by_pid check for it.
			continue
		}
		assert got == expected_by_prefix[ram_target][i], 'RAM -> VRAM imp_fn payload mismatch on page ${i}'
		assert mock.vram_pages[pid] == expected_by_prefix[ram_target][i], 'VRAM backing store mismatch after RAM restore on page ${i}'
	}
	assert mock.imported_by_pid.len >= 1, 'expected at least 1 page imported via imp_fn from RAM'
	mp2_run_until_idle(mut sched, 'ram_restore_job')

	// ------------------------------------------------------------------------
	// Phase 4b (PROVE #3b): NVMe DiskTier -> VRAM Prefix Cache Hit & Bit-Exact Restore
	// ------------------------------------------------------------------------
	mut disk_only_pages := 0
	for h in hashes_by_prefix[disk_target] {
		if h in pt.disk_pages && h !in pt.ram_pages {
			disk_only_pages++
		}
	}
	assert disk_only_pages >= 1, 'expected disk_target prefix ${disk_target} to still reside on DiskTier'

	disk_hits_before := pt.prefix_disk_hits
	radix_hits_before_disk := sched.radix_prefix_hits
	imports_before_disk := mock.import_calls
	mock.imported_by_pid.clear()

	mut disk_re_prompt := prefixes[disk_target].clone()
	disk_re_prompt << u32(96001)
	jid_disk := sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  disk_re_prompt
		max_new_tokens: 1
	}) or { panic('Disk-restore submit failed: ${err}') }

	assert pt.prefix_disk_hits > disk_hits_before, 'expected prefix_disk_hits to increment (before=${disk_hits_before}, after=${pt.prefix_disk_hits})'
	assert sched.radix_prefix_hits == radix_hits_before_disk + 1
	assert mock.import_calls > imports_before_disk, 'expected imp_fn to be called on NVMe -> VRAM restore'

	disk_pids := pt.seq_pages[jid_disk] or { panic('missing seq_pages for Disk-restored job ${jid_disk}') }
	assert disk_pids.len == 2
	for i := 0; i < 2; i++ {
		pid := disk_pids[i]
		got := mock.imported_by_pid[pid] or {
			continue
		}
		assert got == expected_by_prefix[disk_target][i], 'NVMe -> VRAM imp_fn payload mismatch on page ${i}'
		assert mock.vram_pages[pid] == expected_by_prefix[disk_target][i], 'VRAM backing store mismatch after NVMe restore on page ${i}'
	}
	assert mock.imported_by_pid.len >= 1, 'expected at least 1 page imported via imp_fn from DiskTier'
	mp2_run_until_idle(mut sched, 'disk_restore_job')
}

// ============================================================================
// Proof 4: Sabotage Proof (1-Byte Disk Corruption Detection, Zero Silent Corruption)
// ============================================================================

fn test_kv_tier_composition_sabotage_disk_corruption_rejected() {
	tmp_dir := mp2_tmp_dir('3tier_sabotage')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	pool_pages := 6
	page_size := 4
	prefix_len := 8

	cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:                   2
		page_size:                        page_size
		chunk_size:                       32
		draft_tokens:                     0
		mtp_draft_tokens:                 0
		uniprefill_keep_ratio:            1.0
		recurrent_checkpoint_interval_pp: page_size
	})

	mut disk := storage.new_disk_tier(tmp_dir, 16)
	defer {
		disk.close_all()
	}
	mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	pt.attach_disk_tier(&disk)
	pt.set_ram_budget_mb(1)

	mut st := store.new_mmap_store('', 1024)
	mut sched := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	sched.set_dry_run_accept_cap(0)
	sched.gdn_milestones.attach_disk_tier(&disk)

	mut mock := &Mp2MockGpuBacking{
		vram_pages:      map[int][]u8{}
		imported_by_pid: map[int][]u8{}
	}
	mp2_attach_hooks(mut sched, mut pt, mut mock, 16)

	mut prefixes := map[int][]u32{}
	mut hashes_by_prefix := map[int][]u64{}

	// Submit 4 distinct prefixes so Prefix 1 spills all the way VRAM -> RAM -> DiskTier.
	for idx in 1 .. 5 {
		pref, prompt := mp2_make_prompt(idx, prefix_len, u32(88000 + idx))
		prefixes[idx] = pref
		hashes_by_prefix[idx] = kv_core.compute_block_chained_hashes_salted(pref, page_size, 0)
		_ := sched.submit_request(sched_core.SubmitReq{
			prompt_tokens:  prompt
			max_new_tokens: 1
		}) or { panic('sabotage setup submit ${idx} failed: ${err}') }
		mp2_run_until_idle(mut sched, 'sabotage_prefix_${idx}')
	}

	// Pick a spilled page of Prefix 1 that lives strictly on NVMe DiskTier.
	mut target_hash := u64(0)
	mut p1_disk_count := 0
	for h in hashes_by_prefix[1] {
		if h in pt.disk_pages && h !in pt.ram_pages && disk.has_page(h) {
			p1_disk_count++
			if target_hash == 0 {
				target_hash = h
			}
		}
	}
	assert target_hash != 0, 'expected prefix 1 to have a page spilled strictly to DiskTier'

	loc := disk.page_index[target_hash] or { panic('missing DiskTier page_index for ${target_hash}') }
	seg_path := os.join_path(tmp_dir, 'seg_${loc.seg_id:04d}.bin')
	assert os.exists(seg_path), 'expected DiskTier segment file ${seg_path} to exist'

	// SABOTAGE: flip exactly 1 bit inside the stored page payload on disk.
	corrupt_offset := loc.offset + u64(mp2_page_payload_bytes / 2)
	mp2_flip_single_byte_in_file(seg_path, corrupt_offset) or {
		panic('failed to corrupt segment file ${seg_path}: ${err}')
	}

	// Check 4a: Non-destructive DiskTier read_page MUST fail cleanly with CRC32C/checksum error.
	mut read_err_msg := ''
	if _ := disk.read_page(target_hash) {
		panic('SABOTAGE FAILED: disk.read_page silently returned corrupted bytes!')
	} else {
		read_err_msg = err.msg()
	}
	assert read_err_msg.contains('CRC32C mismatch') || read_err_msg.contains('mismatch'), 'expected checksum mismatch error, got: ${read_err_msg}'

	// Check 4b: End-to-end Scheduler re-submit MUST reject the corrupted DiskTier page
	// (corrupted page never promoted to RAM, never counted as a disk hit, no imp_fn
	// call with corrupt bytes, no radix prefix hit, clean cold-prefill fallback).
	disk_hits_before := pt.prefix_disk_hits
	radix_hits_before := sched.radix_prefix_hits
	imports_before := mock.import_calls

	mut re_prompt := prefixes[1].clone()
	re_prompt << u32(99111)
	_ := sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  re_prompt
		max_new_tokens: 1
	}) or { panic('scheduler submit with corrupted disk page should fall back cleanly, got: ${err}') }

	assert target_hash !in pt.ram_pages, 'corrupted disk page must NEVER be promoted into RAM'
	assert pt.prefix_disk_hits < disk_hits_before + u64(p1_disk_count), 'corrupted disk page must NOT count as a prefix_disk_hit'
	assert sched.radix_prefix_hits == radix_hits_before, 'corrupted disk page must NOT count as radix_prefix_hits'
	assert mock.import_calls == imports_before, 'imp_fn must NEVER be called with corrupted disk bytes'
	mp2_run_until_idle(mut sched, 'sabotage_fallback_job')

	// Check 4c: PageTable.load_offloaded_prefix_page (which invokes disk.get_page) MUST
	// return an error and purge the corrupted segment (zero silent corruption).
	purges_before := disk.corrupt_purges
	mut load_err_msg := ''
	if _, _ := pt.load_offloaded_prefix_page(target_hash) {
		panic('SABOTAGE FAILED: pt.load_offloaded_prefix_page silently returned corrupted bytes!')
	} else {
		load_err_msg = err.msg()
	}
	assert load_err_msg.contains('CRC32C mismatch') || load_err_msg.contains('mismatch'), 'expected CRC32C mismatch error on load_offloaded_prefix_page, got: ${load_err_msg}'
	assert disk.corrupt_purges == purges_before + 1, 'expected DiskTier to purge corrupted segment'
}
