// Scope: Unit tests for L4.1b PLE 4-way clock pread cache and GDN int4 UVA milestone cache.
// Targets: open_ple_pread_file, ple_pread_exact, close_ple_pread_file, PleFourWayClockCache,
//          quantize_f32_to_int4_packed, dequantize_int4_packed_to_f32, GdnMilestoneUvaCache,
//          register_host_embed_uva_region, align_up_2m.
// Invariants: Symlinks, directories, and FIFOs rejected fail-closed; cold faults count as misses;
//             clock replacement evicts unreferenced ways; int4 round-trip error bounded; NaN and
//             u64/i64/int32 overflows rejected without wrapping.
module qwen4

import config
import loader.manifest
import loader.runtime
import math
import model.dflash
import model.qwen4.infra
import model.qwen4.runtime as q4rt
import os

#include <sys/stat.h>

fn C.mkfifo(pathname &char, mode u32) int

fn remove_if_exists(path string) {
	if os.exists(path) || os.is_link(path) {
		os.rm(path) or { panic('failed to remove ${path}: ${err.msg()}') }
	}
}

fn test_ple_four_way_clock_cache_and_nofollow_pread() {
	tmp := os.join_path(os.temp_dir(), 'esv_ple_clock_${os.getpid()}.bin')
	link := os.join_path(os.temp_dir(), 'esv_ple_clock_link_${os.getpid()}.bin')
	fifo := os.join_path(os.temp_dir(), 'esv_ple_clock_fifo_${os.getpid()}.pipe')
	remove_if_exists(tmp)
	remove_if_exists(link)
	remove_if_exists(fifo)
	defer {
		remove_if_exists(tmp)
		remove_if_exists(link)
		remove_if_exists(fifo)
	}
	row_bytes := 16
	num_rows := 8
	mut payload := []u8{len: row_bytes * num_rows}
	for r := 0; r < num_rows; r++ {
		for b := 0; b < row_bytes; b++ {
			payload[r * row_bytes + b] = u8((r * 31 + b * 7) & 0xff)
		}
	}
	os.write_file_array(tmp, payload) or { panic(err.msg()) }
	os.symlink(tmp, link) or { panic(err.msg()) }
	if C.mkfifo(fifo.str, u32(0o600)) != 0 {
		panic('mkfifo failed for ${fifo}')
	}

	// Symlink, directory, and FIFO non-regular files must be rejected fail-closed.
	if fd := infra.open_ple_pread_file(link) {
		infra.close_ple_pread_file(fd) or { panic(err.msg()) }
		assert false, 'O_NOFOLLOW must reject symlink'
	}
	if fd := infra.open_ple_pread_file(os.temp_dir()) {
		infra.close_ple_pread_file(fd) or { panic(err.msg()) }
		assert false, 'S_ISREG check must reject directory'
	}
	if fd := infra.open_ple_pread_file(fifo) {
		infra.close_ple_pread_file(fd) or { panic(err.msg()) }
		assert false, 'S_ISREG check must reject FIFO'
	}

	// 1 set x 4 ways: inserting rows 0..3 fills all ways with zero evictions.
	mut cache := infra.new_ple_four_way_clock_cache(tmp, 0, 1, row_bytes) or { panic(err.msg()) }
	defer {
		cache.close() or { panic(err.msg()) }
	}
	mut dst := []u8{len: row_bytes}
	for r := 0; r < 4; r++ {
		hit := cache.get_or_load_row(u64(r), mut dst) or { panic(err.msg()) }
		assert !hit
		assert dst[0] == u8((r * 31) & 0xff)
	}
	assert cache.hits == 0
	assert cache.misses == 4
	assert cache.evictions == 0

	// Row 1 hit updates reference bit and increments hits accurately.
	assert cache.get_or_load_row(u64(1), mut dst) or { panic(err.msg()) }
	assert cache.hits == 1
	assert cache.misses == 4

	// Row 4 triggers clock sweep + eviction of way 0 (all ref_bits cleared on first pass).
	hit4 := cache.get_or_load_row(u64(4), mut dst) or { panic(err.msg()) }
	assert !hit4
	assert cache.evictions == 1
	assert cache.misses == 5
	assert dst[5] == u8((4 * 31 + 5 * 7) & 0xff)

	// Overflow guards: row_id multiplication, base_off + rel_off + row_bytes, and pread offset + count.
	if _ := cache.get_or_load_row(u64(0x7fffffffffffffff), mut dst) {
		assert false, 'overflow row_id must fail closed'
	}
	mut near_end := infra.new_ple_four_way_clock_cache(tmp, i64(infra.ple_max_i64 - u64(row_bytes) + 1), 1,
		row_bytes) or { panic(err.msg()) }
	defer {
		near_end.close() or { panic(err.msg()) }
	}
	if _ := near_end.get_or_load_row(u64(0), mut dst) {
		assert false, 'base_off + rel_off + row_bytes overflow must fail closed'
	}
	fd := infra.open_ple_pread_file(tmp) or { panic(err.msg()) }
	defer {
		infra.close_ple_pread_file(fd) or { panic(err.msg()) }
	}
	if _ := infra.ple_pread_exact(fd, dst.data, u64(row_bytes), i64(infra.ple_max_i64 - 8)) {
		assert false, 'ple_pread_exact offset+count overflow must fail closed'
	}
	if _ := infra.new_ple_four_way_clock_cache(tmp, 0, max_int, row_bytes) {
		assert false, 'num_sets overflow must fail closed'
	}
}

fn test_gdn_milestone_uva_int4_roundtrip_and_embed_binding() {
	mut src := []f32{len: 64}
	for i := 0; i < src.len; i++ {
		src[i] = f32(math.sin(f64(i) * 0.37) * 3.5)
	}
	packed, scales := infra.quantize_f32_to_int4_packed(src) or { panic(err.msg()) }
	restored := infra.dequantize_int4_packed_to_f32(packed, scales, src.len) or { panic(err.msg()) }
	assert restored.len == src.len
	for i := 0; i < src.len; i++ {
		assert math.abs(f64(restored[i] - src[i])) <= 0.35
	}

	// NaN and max_int elem_count overflow guards must fail closed without signed int wraparound.
	mut bad := src.clone()
	bad[7] = f32(math.nan())
	if _, _ := infra.quantize_f32_to_int4_packed(bad) {
		assert false, 'NaN must be rejected'
	}
	if _ := infra.dequantize_int4_packed_to_f32([]u8{}, []f32{}, max_int) {
		assert false, 'max_int elem_count must not wrap negative and bypass buffer check'
	}
	if _ := infra.new_gdn_milestone_uva_cache(max_int, max_int, 0) {
		assert false, 'overflow milestone cache dims must fail closed'
	}

	// GdnMilestoneUvaCache round-trip + checked close.
	mut mc := infra.new_gdn_milestone_uva_cache(4, 64, 0) or { panic(err.msg()) }
	defer {
		mc.close() or { panic(err.msg()) }
	}
	mc.store_milestone(2, 512, src) or { panic(err.msg()) }
	pos, got := mc.load_milestone(2) or { panic(err.msg()) }
	assert pos == 512
	assert got.len == 64
	assert math.abs(f64(got[10] - src[10])) <= 0.35

	// HostEmbedUvaBinding 2 MiB alignment + checked close + align_up_2m overflow guard.
	mut eb := infra.register_host_embed_uva_region(4096, 0) or { panic(err.msg()) }
	assert eb.aligned_bytes == u64(2 * 1024 * 1024)
	eb.close() or { panic(err.msg()) }
	if _ := infra.align_up_2m(u64(0xffffffffffffffff)) {
		assert false, 'align_up_2m overflow must fail closed'
	}
	if _ := infra.register_host_embed_uva_region(u64(0xffffffffffffffff), 0) {
		assert false, 'overflow embed UVA region must fail closed'
	}
}

fn test_gdn_milestone_uva_slot_verify_pack_roundtrip() {
	mut a := &q4rt.Qwen4Arenas{
		cfg: config.RuntimeConfig{
			gdn_state_f16: false
			kv_codec:      ''
		}
		device_arena: runtime.DeviceArena{
			dry_run: true
		}
		manifest: manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				num_hidden_layers:      1
				full_attention_interval: 4
				layer_types:            ['linear_attention']
				linear_num_key_heads:   1
				linear_num_value_heads: 1
				linear_key_head_dim:    4
				linear_value_head_dim:  4
				linear_conv_kernel_dim: 2
			}
		}
		gdn_layers: [0]
	}
	mut df := dflash.DFlashDrafter{}
	mut rt := &q4rt.Qwen4MtpRuntime{
		arenas:          a
		dflash:          &df
		dflash_ready_cb: fn () bool { return false }
	}
	mut sb := &q4rt.Qwen4SlotBank{
		arenas: a
		mtp_rt: rt
	}
	sb.clear_sgf_slot_cb = fn (_ int) {}
	cs, ss := a.gdn_strides()
	assert cs == u64(48)
	assert ss == u64(64)
	elems := a.gdn_milestone_elem_count()
	assert elems == 40
	mut mc := infra.new_gdn_milestone_uva_cache(2, elems, 0) or { panic(err.msg()) }
	defer {
		mc.close() or { panic(err.msg()) }
	}
	a.gdn_milestone_uva = &mc
	defer {
		a.gdn_milestone_uva = unsafe { nil }
	}
	mut orig_f32 := []f32{len: elems}
	for i := 0; i < elems; i++ {
		orig_f32[i] = f32(math.cos(f64(i) * 0.23) * 1.75)
	}
	raw := sb.unpack_gdn_milestone_f32_to_bytes(orig_f32, 1, cs, ss) or { panic(err.msg()) }
	assert raw.len == int(cs + ss)
	_, _ := sb.snapshot_slot_milestone(1, raw.data, unsafe { nil }) or { panic(err.msg()) }
	_, loaded := a.gdn_milestone_uva.load_milestone(1) or { panic(err.msg()) }
	assert loaded.len == elems
	for i := 0; i < elems; i++ {
		assert math.abs(f64(loaded[i] - orig_f32[i])) <= 0.25
	}
	sb.restore_slot_milestone(1, unsafe { nil }, unsafe { nil }, []i64{}, 0) or {
		panic(err.msg())
	}
	// Wrong element count must fail closed.
	if _ := sb.unpack_gdn_milestone_f32_to_bytes([]f32{len: elems - 1}, 1, cs, ss) {
		assert false, 'short f32 milestone slice must fail closed'
	}
}
