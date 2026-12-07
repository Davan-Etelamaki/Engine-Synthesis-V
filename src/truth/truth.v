module truth

import cognition
import config
import encoding.binary
import math
import os
import draft
import kv
import scheduler
import storage
import time

pub struct BuildIdentity {
pub:
	engine_sha   string
	kernel_abi   string = 'es_kernels_v1'
	model_dir    string
	kv_cache_fmt string = 'nvfp4_sealkv'
}

pub struct ConformanceResult {
pub:
	vector_name string
	passed      bool
	max_abs_err f64
	detail      string
}

fn decode_e4m3fn(b u8) f32 {
	sign := if (b & 0x80) != 0 { f32(-1.0) } else { f32(1.0) }
	exp := int((b >> 3) & 0x0f)
	mant := int(b & 0x07)
	if exp == 0 {
		return sign * (f32(mant) / 8.0) * f32(math.pow(2.0, -6))
	}
	if exp == 15 && mant == 7 {
		return f32(0.0)
	}
	return sign * (f32(1.0) + f32(mant) / 8.0) * f32(math.pow(2.0, exp - 7))
}

fn decode_e2m1_nibble(n u8) f32 {
	mags := [f32(0.0), 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
	mag := mags[int(n & 7)]
	return if (n & 8) != 0 { -mag } else { mag }
}

fn splitmix64(x u64) u64 {
	mut z := x ^ 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

pub fn verify_nvfp4_vector(path string) !ConformanceResult {
	data := os.read_bytes(path)!
	if data.len < 12 || data[0..8].bytestr() != 'ESVECNP4' {
		return error('bad nvfp4 vector header: ${path}')
	}
	count := int(binary.little_endian_u32(data[8..12]))
	packed_off := 12
	scales_off := packed_off + count / 2
	exp_off := scales_off + count / 16
	if data.len < exp_off + count * 4 {
		return error('truncated nvfp4 vector: ${path}')
	}
	mut max_err := f64(0.0)
	for i := 0; i < count; i++ {
		byte_val := data[packed_off + i / 2]
		nibble := if (i % 2) == 0 { byte_val & 0x0f } else { (byte_val >> 4) & 0x0f }
		sc := decode_e4m3fn(data[scales_off + i / 16])
		got := decode_e2m1_nibble(nibble) * sc
		bits := binary.little_endian_u32(data[exp_off + i * 4..exp_off + i * 4 + 4])
		want := math.f32_from_bits(bits)
		err := math.abs(f64(got) - f64(want))
		if err > max_err {
			max_err = err
		}
	}
	return ConformanceResult{
		vector_name: os.file_name(path)
		passed: max_err <= 1e-6
		max_abs_err: max_err
		detail: '${count} elements checked'
	}
}

pub fn verify_page_hash_vector(path string) !ConformanceResult {
	data := os.read_bytes(path)!
	if data.len < 12 || data[0..8].bytestr() != 'ESVECPH1' {
		return error('bad page_hash vector header: ${path}')
	}
	num_cases := int(binary.little_endian_u32(data[8..12]))
	mut off := 12
	for c := 0; c < num_cases; c++ {
		prev_h := binary.little_endian_u64(data[off..off + 8])
		off += 8
		ntoks := int(binary.little_endian_u32(data[off..off + 4]))
		off += 4
		mut h := prev_h
		for _ in 0 .. ntoks {
			tok := u64(binary.little_endian_u32(data[off..off + 4]))
			off += 4
			h = splitmix64(h ^ (tok + 0x517cc1b727220a95))
		}
		want := binary.little_endian_u64(data[off..off + 8])
		off += 8
		if h != want {
			return ConformanceResult{
				vector_name: os.file_name(path)
				passed: false
				max_abs_err: 1.0
				detail: 'case ${c} hash mismatch'
			}
		}
	}
	return ConformanceResult{
		vector_name: os.file_name(path)
		passed: true
		max_abs_err: 0.0
		detail: '${num_cases} chained hash cases checked'
	}
}

pub fn verify_store_mmap_vector(path string) !ConformanceResult {
	data := os.read_bytes(path)!
	if data.len < 16 || data[0..8].bytestr() != 'ESVECGS1' {
		return error('bad store_mmap vector header: ${path}')
	}
	cap := int(binary.little_endian_u32(data[8..12]))
	npairs := int(binary.little_endian_u32(data[12..16]))
	mut store := draft.new_mmap_store('', cap)
	mut expected := map[u64]u32{}
	mut off := 16
	for _ in 0 .. npairs {
		k := binary.little_endian_u64(data[off..off + 8])
		v := binary.little_endian_u32(data[off + 8..off + 12])
		off += 12
		store.insert(k, v)
		expected[k] = v
	}
	for k, want in expected {
		got := store.lookup(k) or {
			return ConformanceResult{
				vector_name: os.file_name(path)
				passed: false
				max_abs_err: 1.0
				detail: 'missing key ${k}'
			}
		}
		if got != want {
			return ConformanceResult{
				vector_name: os.file_name(path)
				passed: false
				max_abs_err: 1.0
				detail: 'key ${k}: got ${got}, want ${want}'
			}
		}
	}
	return ConformanceResult{
		vector_name: os.file_name(path)
		passed: true
		max_abs_err: 0.0
		detail: '${npairs} store ops verified'
	}
}

pub fn verify_tool_parser_conformance() ConformanceResult {
	mut p := cognition.StreamParser{}
	payload := '<think>plan</think><tool_call><function=edit_file><parameter=content>hello </parameter> inside value</parameter><parameter=path>/tmp/a.txt</parameter></function></tool_call>'
	deltas := p.feed(payload)
	mut got_reason := ''
	mut got_name := ''
	mut got_content := ''
	mut got_path := ''
	for d in deltas {
		if d.reasoning.len > 0 {
			got_reason += d.reasoning
		}
		if tc := d.tool_call {
			got_name = tc.name
			got_content = tc.args['content'] or { '' }
			got_path = tc.args['path'] or { '' }
		}
	}
	ok := got_reason == 'plan' && got_name == 'edit_file'
		&& got_content == 'hello </parameter> inside value' && got_path == '/tmp/a.txt'
	return ConformanceResult{
		vector_name: 'toolcall_boundary_scan'
		passed: ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail: 'quoted </parameter> boundary + think split'
	}
}

pub fn verify_replay_and_kv_conformance() ConformanceResult {
	cfg := draft.ReplayConfig{
		hybrid_tokens: 8
		max_tokens: 256
		gate_rounds: 1
		relax_veto: true
		batch_cap: true
		ramp_cap: true
	}
	hist := [u32(10), 20, 30, 40, 50, 60, 70, 80, 90, 100, 10, 20, 30, 40, 50, 60, 70, 80]
	sm := draft.match_suffix(hist, 8, 8)
	mut b := draft.new_replay_bandit(8)
	b.observe(cfg, 8, 8)
	w := b.target_width(cfg, sm.matched, 1, 4) // scaled to 256*1/4 = 64, clamped by ramp(8*4=32)
	agrees := b.mtp_agrees(cfg, [u32(90), 999, 999, 999], sm.draft, sm.matched)

	mut pt := kv.new_page_table(4, 256, true, true)
	p0 := pt.alloc_page(true) or { -1 }
	snap := pt.create_snapshot([p0], 128, 0)
	pt.mark_disk_synced(p0)
	reclaimed := pt.reclaim_disk_synced() // ref_count==2 -> must NOT reclaim
	pt.release_snapshot(snap)
	ok := sm.matched == 8 && sm.draft.len == 8 && sm.draft[0] == 90 && w == 32 && agrees && reclaimed == none
	return ConformanceResult{
		vector_name: 'replay_sam_and_xpool'
		passed: ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail: 'suffix=${sm.matched} ramp_w=${w} relax_veto=${agrees}'
	}
}

pub fn verify_suffix_262k_and_disk_tier() !ConformanceResult {
	// 1. O(1) SuffixIndex across 262,144-token context
	mut toks := []u32{len: 262144}
	for i := 0; i < 262144; i++ {
		toks[i] = u32((i * 131) % 50000)
	}
	// Plant an exact 16-token copy run ending at 262143 copied from offset 100000
	for j := 0; j < 24; j++ {
		toks[262144 - 24 + j] = toks[100000 + j]
	}
	mut si := draft.new_suffix_index(8)
	si.update(toks[..262136])
	t0 := time.sys_mono_now()
	sm := si.match_fast(toks[..262136], 16)
	dt_us := f64(time.sys_mono_now() - t0) / 1000.0

	// 2. Real DiskTier binary pread/pwrite + XPool reclaim
	dt_dir := '/tmp/es_disk_tier_conf'
	mut dt := storage.new_disk_tier(dt_dir, 64)
	payload := [u8(1), 2, 3, 4, 5, 6, 7, 8]
	dt.write_page(0x99887766, payload)!
	got := dt.read_page(0x99887766)!
	flushed := dt.flush_on_unload()
	os.rmdir_all(dt_dir) or {}

	// 3. Scheduler.step() continuous batching + GDN commit + graph bucket
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut ms := draft.new_mmap_store('', 64)
	mut pt := kv.new_page_table(8, 256, true, true)
	mut sched := scheduler.new_scheduler(cs, &ms, &pt)
	sched.jobs << scheduler.Job{
		id: 1
		prompt_left: 0
		is_generating: true
		tokens: [u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7, 8]
		bandit: draft.new_replay_bandit(8)
		suffix_idx: draft.new_suffix_index(8)
		gdn_state: kv.new_gdn_slot_state(0, unsafe { nil }, unsafe { nil })
	}
	summary := sched.step([u32(9), 10, 9, 10], 8)
	ok := sm.matched >= 8 && got == payload && flushed == 1 && summary.decode_jobs == 1 && summary.graph_bucket in [8, 16, 32]
	return ConformanceResult{
		vector_name: 'suffix262k_disk_sched'
		passed: ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail: 'lookup=${dt_us:.1f}us matched=${sm.matched} bucket=${summary.graph_bucket}'
	}
}

pub fn run_all_conformance(dir string) ![]ConformanceResult {
	mut results := []ConformanceResult{}
	results << verify_nvfp4_vector(os.join_path(dir, 'nvfp4_quant_dequant.bin'))!
	results << verify_page_hash_vector(os.join_path(dir, 'page_hash.bin'))!
	results << verify_store_mmap_vector(os.join_path(dir, 'store_mmap.bin'))!
	results << verify_tool_parser_conformance()
	results << verify_replay_and_kv_conformance()
	results << verify_suffix_262k_and_disk_tier()!
	return results
}

pub fn check_telemetry_invariants(acc_a u64, acc_w u64) bool {
	return acc_w == 0 || acc_a <= acc_w
}
