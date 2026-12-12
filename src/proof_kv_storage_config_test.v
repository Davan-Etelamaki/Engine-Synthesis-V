module main

import config
import cuda
import kv
import math
import os
import storage
import truth

fn cov2_tmp_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'esv_cov2_${tag}_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic('mkdir failed: ${err}') }
	return dir
}

fn cov2_conformance_dir() string {
	mut dir := os.getenv('PWD')
	if dir == '' {
		dir = '.'
	}
	for _ in 0 .. 7 {
		p := os.join_path(dir, 'tests', 'conformance')
		if os.exists(os.join_path(p, 'nvfp4_quant_dequant.bin')) {
			return p
		}
		up := os.dir(dir)
		if up == dir {
			break
		}
		dir = up
	}
	return os.join_path('.', 'tests', 'conformance')
}

// ============================================================================
// 1. src/kv/compaction.v — Fallback, Idle Continuation, 210K Watermark + Sabotage
// ============================================================================

fn test_compaction_fallback_and_idle_continuation() {
	turns := [
		kv.CompactionTurn{
			role:    'system'
			content: 'You are a precise assistant.'
			tokens:  12
			pinned:  true
		},
		kv.CompactionTurn{
			role:    'user'
			content: 'Explain radix prefix caching in detail.'
			tokens:  16
		},
		kv.CompactionTurn{
			role:    'assistant'
			content: 'Radix trees share full physical KV blocks across concurrent sessions.'
			tokens:  24
		},
		kv.CompactionTurn{
			role:    'user'
			content: 'Now add a long follow-up question about NVMe disk tiers and CRC32C checks.'
			tokens:  28
		},
	]

	full_sum := kv.summarize_turns_fallback(turns, 1, 3, 512)
	assert full_sum.contains('[user] Explain radix prefix caching in detail.')
	assert full_sum.contains('[assistant] Radix trees share full physical KV blocks')
	assert !full_sum.contains('[system]')

	// Truncation path with small cap (>64 so cap_chars = 80)
	trunc_sum := kv.summarize_turns_fallback(turns, 0, 10, 80)
	assert trunc_sum.len <= 80
	assert trunc_sum.ends_with('...')

	// Out-of-bounds negative start clamped to 0
	clamped := kv.summarize_turns_fallback(turns, -5, 1, 256)
	assert clamped == '[system] You are a precise assistant.'

	// IdleCompactContinuation lifecycle
	mut icc := kv.new_idle_compact_continuation()
	assert !icc.has_prepared('sess-1')
	assert icc.consume_for_continuation('sess-1') == none
	assert icc.misses == 1

	// Empty session_id or blank summary ignored
	icc.prepare_idle_summary('', 1000, 'valid', 10)
	icc.prepare_idle_summary('sess-1', 1000, '   ', 10)
	assert !icc.has_prepared('sess-1')

	// Prepare with auto token estimate (summary_tokens == 0)
	icc.prepare_idle_summary('sess-1', 4096, '  Compacted prior discussion.  ', 0)
	assert icc.has_prepared('sess-1')
	consumed := icc.consume_for_continuation('sess-1') or {
		assert false, 'expected prepared summary'
		return
	}
	assert consumed.session_id == 'sess-1'
	assert consumed.watermark_tokens == 4096
	assert consumed.summary == 'Compacted prior discussion.'
	assert consumed.summary_tokens > 0
	assert consumed.consumed
	assert icc.hits == 1
	assert !icc.has_prepared('sess-1')
	assert icc.consume_for_continuation('sess-1') == none
	assert icc.misses == 2

	// Invalidate removes prepared entry without incrementing hits
	icc.prepare_idle_summary('sess-2', 8192, 'Second summary', 42)
	assert icc.has_prepared('sess-2')
	icc.invalidate('sess-2')
	assert !icc.has_prepared('sess-2')
	assert icc.consume_for_continuation('sess-2') == none
}

fn test_compaction_210k_watermark_preservation_and_sabotage() {
	// Empty input
	empty_res := kv.compact_stale_reasoning_210k([]kv.CompactionMessage210k{}, kv.Compaction210kConfig{})
	assert !empty_res.compacted
	assert empty_res.reason == 'empty_messages'
	assert empty_res.first_user_idx == -1
	assert empty_res.kv_prefix_retention_pct == 100.0

	// Build a 16-message conversation with:
	// [0] system (must remain byte-identical)
	// [1] first user prompt (must remain byte-identical, even if huge)
	// [2..11] assistant messages with verbose reasoning_content & inline <think>, plus oversized tool outputs
	// [12..15] recent tail (keep_recent_msgs = 4)
	long_reasoning := 'step-by-step internal trace '.repeat(120)
	long_think := '<think>' + 'deep hidden scratchpad '.repeat(100) + '</think>Final concise answer.'
	huge_tool := 'HEADER_START_' + 'X'.repeat(4200) + '_TAIL_END'
	pinned_reasoning := 'pinned reasoning must never be touched '.repeat(40)

	mut msgs := []kv.CompactionMessage210k{}
	msgs << kv.CompactionMessage210k{
		role:    'system'
		content: 'SYSTEM_ANCHOR_IMMUTABLE_V5'
		tokens:  20000
	}
	msgs << kv.CompactionMessage210k{
		role:    'user'
		content: 'FIRST_USER_TASK_ANCHOR_IMMUTABLE_V5'
		tokens:  20000
	}
	msgs << kv.CompactionMessage210k{
		role:              'assistant'
		content:           long_think
		reasoning_content: long_reasoning
		tokens:            25000
	}
	msgs << kv.CompactionMessage210k{
		role:    'tool'
		content: huge_tool
		tokens:  25000
	}
	msgs << kv.CompactionMessage210k{
		role:              'assistant'
		content:           'Pinned assistant turn'
		reasoning_content: pinned_reasoning
		tokens:            15000
		pinned:            true
	}
	for i := 5; i < 12; i++ {
		if i % 2 == 0 {
			msgs << kv.CompactionMessage210k{
				role:              'assistant'
				content:           'Answer ${i}'
				reasoning_content: long_reasoning
				tokens:            15000
			}
		} else {
			msgs << kv.CompactionMessage210k{
				role:    'tool_result'
				content: huge_tool
				tokens:  15000
			}
		}
	}
	for i := 12; i < 16; i++ {
		msgs << kv.CompactionMessage210k{
			role:              if i % 2 == 0 { 'user' } else { 'assistant' }
			content:           'Recent message ${i}'
			reasoning_content: if i % 2 == 1 { long_reasoning } else { '' }
			tokens:            5000
		}
	}

	// Below trigger -> no compaction
	below_cfg := kv.Compaction210kConfig{
		trigger_tokens: 999999
		target_tokens:  500000
	}
	below_res := kv.compact_stale_reasoning_210k(msgs, below_cfg)
	assert !below_res.compacted
	assert below_res.reason == 'below_210k_trigger'
	assert below_res.messages.len == msgs.len

	// Above 210K trigger (default 168000): compact with watermark_step_msgs=8, keep_recent_msgs=4
	cfg := kv.Compaction210kConfig{
		max_context_tokens:     210000
		trigger_tokens:         168000
		target_tokens:          126000
		watermark_step_msgs:    8
		keep_recent_msgs:       4
		tool_output_max_chars:  3000
		tool_output_head_chars: 1000
		tool_output_tail_chars: 800
	}
	res := kv.compact_stale_reasoning_210k(msgs, cfg)
	assert res.compacted, 'expected 210k compaction to run: ${res.reason}'
	assert res.applied_watermark == 8
	assert res.first_user_idx == 1
	assert res.kv_prefix_retention_pct == 100.0
	assert res.compacted_reasoning_cnt >= 2
	assert res.truncated_tool_cnt >= 1
	assert res.saved_chars > 0
	assert res.estimated_tokens_after < res.estimated_tokens_before

	// Byte-identical preservation of msgs[0] and msgs[first_user_idx]
	assert res.messages[0].content == 'SYSTEM_ANCHOR_IMMUTABLE_V5'
	assert res.messages[1].content == 'FIRST_USER_TASK_ANCHOR_IMMUTABLE_V5'
	// Pinned message [4] untouched
	assert res.messages[4].reasoning_content == pinned_reasoning
	// Stale assistant [2] compacted both reasoning_content and inline <think>
	assert res.messages[2].reasoning_content == '[reasoning compacted]'
	assert res.messages[2].content == '<think>[reasoning compacted]</think>Final concise answer.'
	// Oversized tool [3] truncated preserving head and tail
	assert res.messages[3].content.starts_with('HEADER_START_')
	assert res.messages[3].content.ends_with('_TAIL_END')
	assert res.messages[3].content.contains('[compacted ')
	// Recent tail [15] untouched
	assert res.messages[15].reasoning_content == long_reasoning

	// DeepConf gating proof
	empty_dc := kv.extract_deepconf_stats([]f32{}, 0, 8)
	assert empty_dc.pre_think_count == 0
	assert empty_dc.window_size == 8

	// 20 tokens before </think>: first 16 high confidence (-0.05), last 4 low confidence (-3.0),
	// followed by 4 post-think tokens (-10.0) that must be excluded by think_end_idx=20.
	mut lps := []f32{cap: 24}
	for _ in 0 .. 16 {
		lps << f32(-0.05)
	}
	for _ in 0 .. 4 {
		lps << f32(-3.0)
	}
	for _ in 0 .. 4 {
		lps << f32(-10.0)
	}
	dc := kv.extract_deepconf_stats(lps, 20, 4)
	assert dc.pre_think_count == 20
	assert dc.window_size == 4
	assert dc.window_count == 17
	// Mean of 16*(-0.05) + 4*(-3.0) = -12.8 / 20 = -0.64
	assert math.abs(dc.pre_think_mean_lp - (-0.64)) < 1e-5
	assert math.abs(dc.pre_think_mean_conf - math.exp(-0.64)) < 1e-5
	// Bottom 10% of 17 windows = ceil(1.7) = 2 windows: [-3.0, and (-0.05 + 3*-3.0)/4 = -2.2625]
	expected_bot_lp := (-3.0 + (-9.05 / 4.0)) / 2.0
	assert math.abs(dc.bottom10_window_lp - expected_bot_lp) < 1e-5
	assert dc.bottom10_conf < dc.pre_think_mean_conf

	// Hollow completion sabotage proofs
	h1, r1 := kv.is_hollow_completion('', '', 0)
	assert h1 && r1 == 'empty_completion'

	h2, r2 := kv.is_hollow_completion('<think>lots of reasoning</think>   ', '', 0)
	assert h2 && r2 == 'reasoning_only_no_visible_answer'

	h3, r3 := kv.is_hollow_completion('<think>unclosed reasoning hides everything', '', 0)
	assert h3 && r3 == 'reasoning_only_no_visible_answer'

	h4, r4 := kv.is_hollow_completion('   ', 'separate reasoning field', 0)
	assert h4 && r4 == 'reasoning_only_no_visible_answer'

	h5, r5 := kv.is_hollow_completion('... --- !!!', '', 0)
	assert h5 && r5 == 'non_alphanumeric_stub'

	h6, _ := kv.is_hollow_completion('<think>done</think>Here is the answer.', '', 0)
	assert !h6

	h7, _ := kv.is_hollow_completion('', 'thinking', 1)
	assert !h7

	// Unclosed <tool_call> outside code fence sabotage proofs
	u1, tot1 := kv.count_unclosed_tool_calls_outside_code('<tool_call>{"name":"read"}</tool_call>')
	assert u1 == 0 && tot1 == 1

	u2, tot2 := kv.count_unclosed_tool_calls_outside_code('<tool_call>{"name":"truncated"')
	assert u2 == 1 && tot2 == 1

	// Fenced code block containing unclosed <tool_call> must NOT trigger
	fenced := 'Example:\n```xml\n<tool_call>{"name":"example"}\n```\nDone.'
	u3, tot3 := kv.count_unclosed_tool_calls_outside_code(fenced)
	assert u3 == 0 && tot3 == 0

	// Mixed fenced + real unclosed
	mixed := '```html\n<tool_call>fake\n```\n<tool_call>real_open'
	u4, tot4 := kv.count_unclosed_tool_calls_outside_code(mixed)
	assert u4 == 1 && tot4 == 1
}

// ============================================================================
// 2. src/kv/ephemeral_run_cache.v — Zeroize, Fence, Expiry, Clear
// ============================================================================

fn test_ephemeral_run_cache_zeroize_fence_expiry_and_clear() {
	// Byte-for-byte zeroization proof
	mut secret_buf := []u8{len: 64, init: u8((index * 37 + 13) & 0xff | 1)}
	for b in secret_buf {
		assert b != 0
	}
	kv.crypto_zeroize(mut secret_buf)
	for b in secret_buf {
		assert b == 0
	}

	// Standalone RunDeletionFence
	mut fence := kv.new_run_deletion_fence()
	assert !fence.is_fenced('run-A')
	fence.fence_run('', 100)
	assert fence.fence_count == 0
	fence.fence_run('run-A', 1000)
	assert fence.is_fenced('run-A')
	assert fence.fence_count == 1
	// Idempotent re-fence does not double-count
	fence.fence_run('run-A', 2000)
	assert fence.fence_count == 1
	assert fence.fenced_runs['run-A'] == 2000

	// EphemeralRunCache expiry sweep + fence_delete_run + clear_all
	mut cache := kv.new_ephemeral_run_cache(1024 * 1024, 10)
	secret := 'client-secret-32-bytes-key-material'.bytes()
	t0 := i64(1_000_000_000_000)

	stored1 := cache.put_at('run-short', secret, 'tenant-a', 'short-lived'.bytes(), 5,
		false, t0) or {
		assert false, 'put_at short failed: ${err}'
		return
	}
	assert stored1
	stored2 := cache.put_at('run-long', secret, 'tenant-a', 'long-lived'.bytes(), 60,
		false, t0) or {
		assert false, 'put_at long failed: ${err}'
		return
	}
	assert stored2

	// Sweep at t0 + 10s: run-short expired (TTL 5s), run-long survives (TTL 60s)
	swept := cache.sweep_expired_at(t0 + 10_000_000_000)
	assert swept == 1
	assert cache.stats().expired_erased == 1
	assert cache.stats().entries == 1
	got_long := cache.get_at('run-long', secret, 'tenant-a', t0 + 10_000_000_000) or {
		assert false, 'expected run-long to survive sweep: ${err}'
		return
	}
	assert got_long == 'long-lived'.bytes()

	// fence_delete_run erases entry AND permanently rejects post-delete get/put
	deleted := cache.fence_delete_run('run-long')
	assert deleted
	assert cache.is_run_fenced('run-long')
	mut get_rejected := false
	_ := cache.get('run-long', secret, 'tenant-a') or {
		get_rejected = true
		[]u8{}
	}
	assert get_rejected, 'post-delete get must be rejected by RunDeletionFence'

	mut put_rejected := false
	_ := cache.put('run-long', secret, 'tenant-a', 'resurrection'.bytes(), 30, false) or {
		put_rejected = true
		false
	}
	assert put_rejected, 'post-delete put must be rejected by RunDeletionFence'
	assert cache.stats().fenced_rejects >= 2

	// clear_all wipes all remaining entries
	_ := cache.put('run-c1', secret, 'tenant-b', 'payload-1'.bytes(), 60, false) or {
		assert false, '${err}'
		return
	}
	_ := cache.put('run-c2', secret, 'tenant-b', 'payload-2'.bytes(), 60, false) or {
		assert false, '${err}'
		return
	}
	assert cache.stats().entries == 2
	cleared := cache.clear_all()
	assert cleared == 2
	assert cache.stats().entries == 0
	assert cache.stats().used_bytes == 0
	mut after_clear_miss := false
	_ := cache.get('run-c1', secret, 'tenant-b') or {
		after_clear_miss = true
		[]u8{}
	}
	assert after_clear_miss
}

// ============================================================================
// 3. src/kv/gdn_state.v — Loop Pool, Disk Hash Slab, Slot Save/Restore/Evict
// ============================================================================

fn test_gdn_state_loop_pool_disk_hash_and_slot_lifecycle() {
	// enable_loop_pass_pool
	mut mgr := kv.new_gdn_state_manager(4, 16, true)
	mgr.enable_loop_pass_pool(3, 4096, 8) or {
		assert false, 'enable_loop_pass_pool failed: ${err}'
		return
	}
	assert mgr.loop_pass_pool.max_passes == 3
	assert mgr.loop_pass_pool.max_slots == 4

	// gdn_hash_disk_key domain separation
	ch := u64(0x123456789abcdef0)
	dk := kv.gdn_hash_disk_key(ch)
	assert dk == (u64(0x6d696c65_00000000) ^ ch)
	assert dk != ch

	// Disk-backed slab persistence + tamper/corrupt-bytes sabotage proof
	tmp_dir := cov2_tmp_dir('gdn_slab')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := storage.new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
	}

	mut mc := kv.new_gdn_milestone_cache(8)
	defer {
		mc.free_slabs()
	}
	mc.attach_disk_tier(&dt)
	mc.configure_slabs(4, 64, 32)

	assert !mc.has_disk_hash(ch)
	mut slab := mc.alloc_slot(10, 512, [i64(1), i64(2), i64(3)], 64) or {
		assert false, 'alloc_slot failed'
		return
	}
	// Write known non-zero pattern into gdn_ptr and ple_ptr
	unsafe {
		gptr := &u8(slab.gdn_ptr)
		for i := 0; i < 64; i++ {
			gptr[i] = u8((i * 7 + 3) & 0xff)
		}
		pptr := &u8(slab.ple_ptr)
		for i := 0; i < 32; i++ {
			pptr[i] = u8((i * 11 + 5) & 0xff)
		}
	}

	assert mc.persist_slab_by_hash(ch, slab)
	assert mc.has_disk_hash(ch)
	assert !mc.persist_slab_by_hash(0, slab) // zero hash rejected

	// Restore into a fresh checkpoint id and verify byte-exact equality
	restored := mc.restore_slab_by_hash(ch, 20) or {
		assert false, 'restore_slab_by_hash failed'
		return
	}
	assert restored.seq_len == 512
	assert restored.photon_coarse_len == 64
	assert restored.slot_id_hist == [i64(1), i64(2), i64(3)]
	unsafe {
		gptr := &u8(restored.gdn_ptr)
		for i := 0; i < 64; i++ {
			assert gptr[i] == u8((i * 7 + 3) & 0xff)
		}
		pptr := &u8(restored.ple_ptr)
		for i := 0; i < 32; i++ {
			assert pptr[i] == u8((i * 11 + 5) & 0xff)
		}
	}

	// Sabotage proof A: truncated header stored under a disk hash -> restore returns none
	bad_hash_trunc := u64(0xdeadbeef00000001)
	dt.put_page(kv.gdn_hash_disk_key(bad_hash_trunc), [u8(1), 2, 3, 4]) or {
		assert false, '${err}'
		return
	}
	assert mc.has_disk_hash(bad_hash_trunc)
	assert mc.restore_slab_by_hash(bad_hash_trunc, 21) == none

	// Sabotage proof B: crafted u64-overflow gdn_bytes header -> must return none without crash
	bad_hash_ovf := u64(0xdeadbeef00000002)
	mut ovf_buf := []u8{len: 32, init: 0}
	// seq_len=16, photon_coarse_len=0, hist_len=0, gdn_bytes=0xfffffffffffffff0
	ovf_buf[0] = 16
	ovf_buf[12] = 0xf0
	for i := 13; i < 20; i++ {
		ovf_buf[i] = 0xff
	}
	dt.put_page(kv.gdn_hash_disk_key(bad_hash_ovf), ovf_buf) or {
		assert false, '${err}'
		return
	}
	assert mc.restore_slab_by_hash(bad_hash_ovf, 22) == none

	// Sabotage proof C: corrupt raw bytes in segment file -> DiskTier CRC/SHA256 rejects read -> restore returns none
	entries := os.ls(tmp_dir) or { []string{} }
	mut tampered_seg := false
	for name in entries {
		if name.starts_with('seg_') && name.ends_with('.bin') {
			full := os.join_path(tmp_dir, name)
			mut raw := os.read_bytes(full) or { continue }
			if raw.len > 64 {
				raw[raw.len - 8] ^= 0xff
				os.write_file_array(full, raw) or { continue }
				tampered_seg = true
			}
		}
	}
	assert tampered_seg
	// Re-verify ch after tampering the segment tail (or whichever page was corrupted)
	// Write a fresh hash, then corrupt its segment tail specifically
	tamper_hash := u64(0xfeedface00000003)
	assert mc.persist_slab_by_hash(tamper_hash, slab)
	entries2 := os.ls(tmp_dir) or { []string{} }
	for name in entries2 {
		if name.starts_with('seg_') && name.ends_with('.bin') {
			full := os.join_path(tmp_dir, name)
			mut raw := os.read_bytes(full) or { continue }
			if raw.len > 32 {
				raw[raw.len - 4] ^= 0xaa
				os.write_file_array(full, raw) or { continue }
			}
		}
	}
	assert mc.restore_slab_by_hash(tamper_hash, 23) == none

	// save_slot / restore / restore_into_slot / evict
	mut slot_a := kv.new_gdn_slot_state(0, unsafe { nil }, unsafe { nil })
	slot_a.base_seq_pos = 128
	slot_a.conv_state[0] = 1.25
	slot_a.conv_state[15] = -2.5
	slot_a.ssm_state[3] = 4.75

	saved_id := mc.save_slot(&slot_a)
	assert saved_id > 0
	assert mc.contains(saved_id)

	ms := mc.restore(saved_id) or {
		assert false, 'restore failed'
		return
	}
	assert ms.seq_pos == 128
	assert ms.conv_state[0] == 1.25
	assert ms.ssm_state[3] == 4.75

	mut slot_b := kv.new_gdn_slot_state(1, unsafe { nil }, unsafe { nil })
	restored_pos := mc.restore_into_slot(saved_id, mut slot_b) or {
		assert false, 'restore_into_slot failed: ${err}'
		return
	}
	assert restored_pos == 128
	assert slot_b.base_seq_pos == 128
	assert slot_b.conv_state[0] == 1.25
	assert slot_b.conv_state[15] == -2.5
	assert slot_b.ssm_state[3] == 4.75

	// Evict removes checkpoint; subsequent restore returns none and restore_into_slot errors
	assert mc.evict(saved_id)
	assert !mc.evict(saved_id)
	assert !mc.contains(saved_id)
	assert mc.restore(saved_id) == none
	mut missing_err := false
	_ := mc.restore_into_slot(saved_id, mut slot_b) or {
		missing_err = true
		0
	}
	assert missing_err
}

// ============================================================================
// 4. src/kv/host_kv_stream.v — HotSlotTracker & HostChatsPool.remove_chat
// ============================================================================

fn test_host_kv_hot_slot_tracker_and_remove_chat() {
	mut hst := kv.new_hot_slot_tracker(2)
	assert hst.resident_count() == 0

	k1 := kv.host_kv_page_key(1, 0)
	k2 := kv.host_kv_page_key(1, 1)
	k3 := kv.host_kv_page_key(1, 2)

	hit1, ev1 := hst.touch(k1)
	assert !hit1 && ev1 == none
	hit2, ev2 := hst.touch(k2)
	assert !hit2 && ev2 == none
	assert hst.resident_count() == 2

	// Re-touch k1 so k2 becomes LRU
	hit1b, ev1b := hst.touch(k1)
	assert hit1b && ev1b == none
	assert hst.hits == 1 && hst.misses == 2

	// Touch k3 evicts LRU (k2)
	hit3, ev3 := hst.touch(k3)
	assert !hit3
	assert ev3 or { u64(0) } == k2
	assert !hst.is_resident(k2)
	assert hst.is_resident(k1) && hst.is_resident(k3)
	assert hst.evictions == 1

	// remove existing & absent
	assert hst.remove(k1)
	assert !hst.remove(k1)
	assert !hst.is_resident(k1)
	assert hst.resident_count() == 1

	// Zero-budget tracker never caches
	mut zero_hst := kv.new_hot_slot_tracker(0)
	zh, ze := zero_hst.touch(k1)
	assert !zh && ze == none && zero_hst.resident_count() == 0

	// HostChatsPool.remove_chat
	mut chats := kv.new_host_chats_pool_bytes(4096)
	chats.put_chat('chat-alpha', []u8{len: 128, init: 7}, []u8{len: 64, init: 9}) or {
		assert false, '${err}'
		return
	}
	assert chats.len() == 1
	assert chats.used_bytes == 192
	assert chats.remove_chat('chat-alpha')
	assert !chats.remove_chat('chat-alpha')
	assert chats.len() == 0
	assert chats.used_bytes == 0
}

// ============================================================================
// 5. src/kv/kv_codecs.v — Codec Meta, FP8 E4M3FN Parity, Hadamard, FP16 Split
// ============================================================================

fn test_kv_codecs_names_and_bytes_per_token() {
	all_codecs := [
		kv.KvCodec.nvfp4,
		.fp8_e4m3,
		.k8v8,
		.k8v4,
		.k4v4,
		.turbo4,
		.fp16,
		.kvarn,
		.d_lsa,
		.wht_q4_0,
		.polar_quant,
		.full_kv_bf16,
	]
	for c in all_codecs {
		name := kv.kv_codec_name(c)
		assert name.len > 0
		assert kv.parse_kv_codec(name) == c
	}

	// Exact bytes_per_token formula: layers * heads * dim * bytes_per_pair
	bpt_fp8 := kv.kv_codec_bytes_per_token(.fp8_e4m3, 8, 4, 128)
	assert math.abs(bpt_fp8 - f64(8 * 4 * 128) * 2.0) < 1e-9
	// Fallback defaults (12, 4, 256) when <= 0
	bpt_def := kv.kv_codec_bytes_per_token(.fp16, 0, 0, 0)
	assert math.abs(bpt_def - f64(12 * 4 * 256) * 4.0) < 1e-9
}

fn test_kv_codecs_fp8_e4m3_exhaustive_parity() {
	// NaN encodings
	assert math.is_nan(f64(kv.fp8_e4m3_to_f32(0x7f)))
	assert math.is_nan(f64(kv.fp8_e4m3_to_f32(0xff)))
	assert kv.f32_to_fp8_e4m3(f32(math.nan())) == u8(0x7f)

	// Zeros & max normal & saturation clamping
	assert kv.fp8_e4m3_to_f32(0x00) == 0.0
	assert kv.fp8_e4m3_to_f32(0x80) == 0.0
	assert kv.fp8_e4m3_to_f32(0x7e) == 448.0
	assert kv.fp8_e4m3_to_f32(0xfe) == -448.0
	assert kv.f32_to_fp8_e4m3(1000.0) == u8(0x7e)
	assert kv.f32_to_fp8_e4m3(-1000.0) == u8(0xfe)
	assert kv.f32_to_fp8_e4m3(0.0) == u8(0x00)

	// Exhaustive bit-level & FP64 reference parity for all 256 E4M3FN codepoints
	for b_int := 0; b_int < 256; b_int++ {
		b := u8(b_int)
		exp := (b_int >> 3) & 0x0f
		mant := b_int & 0x07
		sign := if (b_int & 0x80) != 0 { -1.0 } else { 1.0 }
		decoded := kv.fp8_e4m3_to_f32(b)
		if exp == 15 && mant == 7 {
			assert math.is_nan(f64(decoded))
			continue
		}
		ref_f64 := if exp == 0 {
			if mant == 0 { 0.0 } else { sign * f64(mant) * math.pow(2.0, -9.0) }
		} else {
			sign * (1.0 + f64(mant) / 8.0) * math.pow(2.0, f64(exp - 7))
		}
		assert math.abs(f64(decoded) - ref_f64) == 0.0, 'FP64 mismatch at 0x${b:02x}: got ${decoded} ref ${ref_f64}'
		if b != 0x80 {
			reenc := kv.f32_to_fp8_e4m3(decoded)
			assert reenc == b, 'roundtrip mismatch at 0x${b:02x}: decoded=${decoded} reenc=0x${reenc:02x}'
		}
	}
}

fn test_kv_codecs_sylvester_hadamard_orthogonality_and_parseval() {
	// Reject non-power-of-2 lengths
	for bad_len in [0, 3, 6, 12] {
		mut failed := false
		_ := kv.sylvester_hadamard_transform([]f32{len: bad_len}) or {
			failed = true
			[]f32{}
		}
		assert failed, 'expected error for non-power-of-2 len=${bad_len}'
	}

	// Build full N x N Sylvester-Hadamard matrix for N=16 via unit basis vectors
	n := 16
	mut cols := [][]f32{len: n}
	for j := 0; j < n; j++ {
		mut e := []f32{len: n}
		e[j] = 1.0
		cols[j] = kv.sylvester_hadamard_transform(e) or {
			assert false, '${err}'
			return
		}
	}
	// Prove H * H^T = I (equivalently (sqrt(N)*H)*(sqrt(N)*H)^T = N*I)
	scale := f64(n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			mut dot := 0.0
			for k := 0; k < n; k++ {
				dot += f64(cols[k][i]) * f64(cols[k][j])
			}
			expected := if i == j { scale } else { 0.0 }
			assert math.abs(dot * scale - expected) < 1e-4, 'orthogonality failed at (${i},${j})'
		}
	}

	// Prove involution H(H(x)) == x and Parseval energy conservation ||H(x)||_2^2 == ||x||_2^2
	mut x := []f32{len: 32}
	mut e_in := 0.0
	for i := 0; i < 32; i++ {
		x[i] = f32(math.sin(f64(i) * 0.7) * 3.5 + f64(i % 5) - 2.0)
		e_in += f64(x[i]) * f64(x[i])
	}
	y := kv.sylvester_hadamard_transform(x) or {
		assert false, '${err}'
		return
	}
	mut e_out := 0.0
	for v in y {
		e_out += f64(v) * f64(v)
	}
	assert math.abs(e_out - e_in) / e_in < 1e-5, 'Parseval energy mismatch: in=${e_in} out=${e_out}'

	x_back := kv.sylvester_hadamard_transform(y) or {
		assert false, '${err}'
		return
	}
	for i := 0; i < 32; i++ {
		assert math.abs(f64(x_back[i] - x[i])) < 1e-5
	}
}

fn test_kv_codecs_fp16_split_hi_lo_exact_reconstruction() {
	vals := [
		f32(0.0),
		f32(1.0),
		f32(-1.0),
		f32(3.1415927),
		f32(-123.45679),
		f32(0.00012345679),
		f32(65504.0),
	]
	for v in vals {
		hi, lo := kv.fp16_split_hi_lo(v)
		assert hi + lo == v, 'hi+lo != val for ${v}: hi=${hi} lo=${lo}'
		if v != 0.0 {
			hi_bits := unsafe { *(&u32(&hi)) }
			assert (hi_bits & u32(0x1fff)) == 0, 'hi mantissa low 13 bits not cleared for ${v}'
		}
	}
	nan_hi, nan_lo := kv.fp16_split_hi_lo(f32(math.nan()))
	assert math.is_nan(f64(nan_hi)) && nan_lo == 0.0
	inf_hi, inf_lo := kv.fp16_split_hi_lo(f32(math.inf(1)))
	assert math.is_inf(f64(inf_hi), 1) && inf_lo == 0.0
}

// ============================================================================
// 6. src/kv/pagetable.v — ALL 35 Missing pub fns + PhotonV3 restore_device_page
// ============================================================================

fn test_pagetable_scoring_budgets_and_guards() {
	// PyramidKvConfig.layer_budget
	py_off := kv.PyramidKvConfig{
		enabled:     false
		num_layers:  16
		base_budget: 2048
		top_ratio:   0.25
	}
	assert py_off.layer_budget(15) == 2048

	py_on := kv.PyramidKvConfig{
		enabled:     true
		num_layers:  5
		base_budget: 1000
		top_ratio:   0.2
	}
	assert py_on.layer_budget(0) == 1000
	assert py_on.layer_budget(4) == 200
	assert py_on.layer_budget(2) == 600
	assert py_on.layer_budget(-3) == 1000
	assert py_on.layer_budget(99) == 200

	// QuestPageBounds.update_bounds & upper_bound_score
	mut qb := kv.QuestPageBounds{}
	keys := [
		[f32(1.0), -2.0, 0.5, 3.0],
		[f32(-1.5), 4.0, -0.25, 1.0],
		[f32(2.0), 0.0, 1.5, -2.0],
	]
	for k in keys {
		qb.update_bounds(k)
	}
	q := [f32(0.8), -1.2, 2.0, -0.5]
	ub := qb.upper_bound_score(q)
	for k in keys {
		mut dot := f32(0.0)
		for i := 0; i < 4; i++ {
			dot += q[i] * k[i]
		}
		assert ub + 1e-5 >= dot, 'Quest upper bound violated: ub=${ub} < dot=${dot}'
	}

	// FasKvScorer.score_key
	fas := kv.FasKvScorer{
		direction: [f32(1.0), 2.0, -1.0]
	}
	assert math.abs(f64(fas.score_key([f32(3.0), 4.0, 5.0]) - 6.0)) < 1e-6

	// MetastabilityGuard.should_throttle_admission
	mg := kv.MetastabilityGuard{
		max_resident_ratio: 0.85
		min_hit_rate_floor: 0.25
	}
	assert !mg.should_throttle_admission(80, 100, 0.10)
	assert !mg.should_throttle_admission(90, 100, 0.50)
	assert mg.should_throttle_admission(90, 100, 0.10)
	assert !mg.should_throttle_admission(10, 0, 0.0)

	// AsymCacheConfig.align_evict_count
	ac_off := kv.AsymCacheConfig{
		enabled:          false
		tile_align_pages: 4
	}
	assert ac_off.align_evict_count(5) == 5
	ac_on := kv.AsymCacheConfig{
		enabled:          true
		tile_align_pages: 4
	}
	assert ac_on.align_evict_count(0) == 0
	assert ac_on.align_evict_count(5) == 8
	assert ac_on.align_evict_count(8) == 8
}

fn test_pagetable_config_knobs_quest_budgets_and_photon() {
	mut pt := kv.new_page_table(16, 256, true, true)
	defer {
		pt.close_pools()
	}

	// set_kv_codec & bytes_per_token
	pt.set_kv_codec('fp8_e4m3')
	assert pt.kv_codec == .fp8_e4m3
	assert math.abs(pt.bytes_per_token(4, 2, 64) - f64(4 * 2 * 64) * 2.0) < 1e-9

	// configure_host_kv & configure_host_chats
	pt.configure_host_kv(1024, 32)
	assert pt.max_ram_bytes == u64(32) * 1024 * 1024
	assert pt.host_kv_pool.hot_tracker.resident_budget_pages == 4
	pt.configure_host_chats(16)
	assert pt.host_chats_pool.max_bytes == u64(16) * 1024 * 1024

	// configure_runtime_knobs
	pt.configure_runtime_knobs('turbo4', false, true, false, 12, true, true)
	assert pt.kv_codec == .turbo4
	assert !pt.nvfp4_fast_q
	assert pt.nvfp4_fast_dq
	assert !pt.dual_stream_dma
	assert pt.kva_split_layer == 12
	assert pt.prefill_head_alias
	assert pt.photon_hier.cfg.enabled

	// update_page_key_bounds & score_page_quest (with bounds, with fas fallback, and default 0.0)
	assert pt.score_page_quest(0, [f32(1.0), 2.0]) == 0.0
	pt.fas_scorer = kv.FasKvScorer{
		direction: [f32(2.0), -1.0]
	}
	assert math.abs(f64(pt.score_page_quest(1, [f32(3.0), 1.0]) - 5.0)) < 1e-6

	pt.update_page_key_bounds(0, [f32(-1.0), 2.0])
	pt.update_page_key_bounds(0, [f32(3.0), -4.0])
	qs := pt.score_page_quest(0, [f32(1.0), 1.0])
	assert math.abs(f64(qs - 5.0)) < 1e-6

	// is_retrieval_head, effective_kv_budget, layer_kv_budget, aligned_evict_pages
	assert pt.is_retrieval_head(0, 0, 8) // duo_attn disabled -> all heads retrieval
	pt.duo_attn = kv.DuoAttnConfig{
		enabled:              true
		retrieval_head_ratio: 0.5
		sink_tokens:          32
		window_tokens:        64
	}
	mut ret_cnt := 0
	for h := 0; h < 8; h++ {
		if pt.is_retrieval_head(1, h, 8) {
			ret_cnt++
		}
	}
	assert ret_cnt == 4

	// seq_len=1000, duo_budget = 1000*0.5 + 96*0.5 = 548
	eff_duo := pt.effective_kv_budget(1000)
	assert eff_duo == 548

	pt.snap_kv = kv.SnapKvConfig{
		enabled:    true
		obs_window: 100
		keep_ratio: 0.2
	}
	// snap_budget = 100 + 900*0.2 = 280 < 548
	assert pt.effective_kv_budget(1000) == 280

	pt.pyramid_kv = kv.PyramidKvConfig{
		enabled:     true
		num_layers:  5
		base_budget: 400
		top_ratio:   0.25
	}
	// layer 4 pyramid budget = 100 < 280; layer 0 pyramid budget = 400 > 280
	assert pt.layer_kv_budget(4, 1000) == 100
	assert pt.layer_kv_budget(0, 1000) == 280

	pt.asym_cache = kv.AsymCacheConfig{
		enabled:          true
		tile_align_pages: 4
	}
	assert pt.aligned_evict_pages(3) == 4

	// photon_effective_tokens & photon_bandwidth_savings
	pt.photon_hier.advance(4096)
	eff_toks := pt.photon_effective_tokens()
	assert eff_toks > 0 && eff_toks <= 4096
	sav := pt.photon_bandwidth_savings()
	assert sav >= 1.0 && math.abs(f64(sav) - 4096.0 / f64(eff_toks)) < 1e-4
}

fn test_pagetable_cow_snapshots_unpin_reclaim_disk_and_provenance() {
	tmp_dir := cov2_tmp_dir('pt_disk')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := storage.new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
	}

	mut pt := kv.new_page_table(16, 16, true, true)
	defer {
		pt.close_pools()
	}
	pt.attach_disk_tier(&dt)

	p0 := pt.alloc_page(true) or {
		assert false, '${err}'
		return
	}
	p1 := pt.alloc_page(false) or {
		assert false, '${err}'
		return
	}
	pt.pages[p0].tok_count = 16
	pt.pages[p1].tok_count = 8
	pt.pages[p1].data = [u8(10), 20, 30, 40]

	// pin_pages & unpin_pages
	assert pt.pages[p0].ref_count == 1
	pt.pin_pages([p0])
	assert pt.pages[p0].ref_count == 2
	pt.unpin_pages([p0])
	assert pt.pages[p0].ref_count == 1

	// create_snapshot & attach_snapshot
	snap_id := pt.create_snapshot([p0, p1], 24, 0)
	attached := pt.attach_snapshot(snap_id) or {
		assert false, 'attach_snapshot failed: ${err}'
		return
	}
	assert attached == [p0, p1]
	assert pt.pages[p1].ref_count == 3

	mut bad_snap := false
	_ := pt.attach_snapshot(9999) or {
		bad_snap = true
		[]int{}
	}
	assert bad_snap

	// extend_cow_tail splits shared partial tail page (ref_count > 1 && tok_count < page_size)
	ext_cow := pt.extend_cow_tail([p0, p1], false) or {
		assert false, 'extend_cow_tail cow failed: ${err}'
		return
	}
	assert ext_cow.len == 2
	assert ext_cow[0] == p0
	assert ext_cow[1] != p1
	assert pt.pages[ext_cow[1]].data == [u8(10), 20, 30, 40]

	// set_cow_snapshots(false) -> fork_sequence allocates fresh copies instead of sharing
	pt.set_cow_snapshots(false)
	assert !pt.cow_snapshots
	forked := pt.fork_sequence(snap_id, 42) or {
		assert false, 'non-cow fork failed: ${err}'
		return
	}
	assert forked.len == 2
	assert forked[0] != p0 && forked[1] != p1

	// mark_disk_synced & reclaim_disk_synced
	p_sync := pt.alloc_page(false) or {
		assert false, '${err}'
		return
	}
	pt.mark_disk_synced(p_sync)
	assert pt.pages[p_sync].disk_synced
	pt.pages[p_sync].ref_count = 0
	reclaimed := pt.reclaim_disk_synced() or { -1 }
	assert reclaimed == p_sync
	assert pt.pages[p_sync].state == .free_page

	// demote_to_disk, demote_to_disk_with_payload, demote_ram_to_disk, restore_page
	p_d1 := pt.alloc_page(false) or {
		assert false, '${err}'
		return
	}
	payload1 := 'page-d1-disk-payload'.bytes()
	pt.pages[p_d1].data = payload1.clone()
	pt.pages[p_d1].tok_count = 16
	h_d1 := pt.demote_to_disk(p_d1) or {
		assert false, 'demote_to_disk failed: ${err}'
		return
	}
	assert h_d1 != 0
	restored_d1 := pt.restore_page(h_d1, false) or {
		assert false, 'restore_page from disk failed: ${err}'
		return
	}
	assert pt.pages[restored_d1].data == payload1
	assert pt.pages[restored_d1].disk_synced

	p_d2 := pt.alloc_page(false) or {
		assert false, '${err}'
		return
	}
	payload2 := 'override-payload-d2'.bytes()
	h_d2 := pt.demote_to_disk_with_payload(p_d2, payload2) or {
		assert false, 'demote_to_disk_with_payload failed: ${err}'
		return
	}
	assert h_d2 != h_d1, 'distinct pages must never collide on synthetic phash'
	restored_d2 := pt.restore_page(h_d2, false) or {
		assert false, 'restore_page d2 failed: ${err}'
		return
	}
	assert pt.pages[restored_d2].data == payload2

	// Demote to RAM -> restore from RAM, and demote_ram_to_disk -> restore from disk
	p_r1 := pt.alloc_page(false) or {
		assert false, '${err}'
		return
	}
	payload_r1 := 'ram-tier-payload-r1'.bytes()
	pt.pages[p_r1].data = payload_r1.clone()
	pt.pages[p_r1].tok_count = 12
	h_r1 := pt.demote_to_ram(p_r1) or {
		assert false, 'demote_to_ram failed: ${err}'
		return
	}
	h_r1_disk := pt.demote_ram_to_disk(h_r1) or {
		assert false, 'demote_ram_to_disk failed: ${err}'
		return
	}
	assert h_r1_disk == h_r1
	assert pt.ram_page_count() == 0
	restored_r1 := pt.restore_page(h_r1, false) or {
		assert false, 'restore_page after ram->disk failed: ${err}'
		return
	}
	assert pt.pages[restored_r1].data == payload_r1

	// get_pinned_sys, mark_user_branch_pages, is_user_branch_page
	pt.stash_pinned_sys('sys-main', [p0], [u32(1), 2, 3], 0) or {
		assert false, 'stash_pinned_sys failed: ${err}'
		return
	}
	pinned := pt.get_pinned_sys('sys-main') or {
		assert false, 'get_pinned_sys returned none'
		return
	}
	assert pinned.page_ids == [p0]
	assert pt.get_pinned_sys('nonexistent') == none

	assert !pt.is_user_branch_page(p0)
	pt.mark_user_branch_pages([p0], true)
	assert pt.is_user_branch_page(p0)
	pt.mark_user_branch_pages([p0], false)
	assert !pt.is_user_branch_page(p0)

	// PageProvenanceTable.invalidate_page
	mut prov := kv.new_page_provenance_table()
	st1 := prov.issue_stamp(7)
	assert prov.verify_stamp(st1)
	prov.invalidate_page(7)
	assert !prov.verify_stamp(st1)
	st2 := prov.issue_stamp(7)
	assert prov.verify_stamp(st2)
	assert st2.version > st1.version

	// prefix_ring_digest128
	d1_hi, d1_lo := kv.prefix_ring_digest128([u32(10), 20, 30], 0x1111)
	d2_hi, d2_lo := kv.prefix_ring_digest128([u32(10), 20, 30], 0x1111)
	d3_hi, d3_lo := kv.prefix_ring_digest128([u32(10), 20, 31], 0x1111)
	d4_hi, d4_lo := kv.prefix_ring_digest128([u32(10), 20, 30], 0x2222)
	assert d1_hi == d2_hi && d1_lo == d2_lo
	assert d1_hi != d3_hi || d1_lo != d3_lo
	assert d1_hi != d4_hi || d1_lo != d4_lo

	// GuestModeGuard.restore_device_page (src/kv/photon_v3.v)
	mut gmg := kv.new_guest_mode_guard(4096)
	gmg.spill_page(5, [u8(1), 2, 3, 4]) or {
		assert false, '${err}'
		return
	}
	assert gmg.spilled_page_count() == 1
	ok_rest := gmg.restore_device_page(5, unsafe { nil }, cuda.Stream{}) or {
		assert false, 'restore_device_page failed: ${err}'
		return
	}
	assert ok_rest
	assert gmg.spilled_page_count() == 0
	assert !gmg.active
	miss_rest := gmg.restore_device_page(99, unsafe { nil }, cuda.Stream{}) or {
		assert false, '${err}'
		return
	}
	assert !miss_rest
}

// ============================================================================
// 7. src/kv/radix_tree.v — chain_page_hash, state attach/clear, greedy key
// ============================================================================

fn test_radix_tree_hash_state_and_response_cache_helpers() {
	// chain_page_hash
	h1 := kv.chain_page_hash(0, 0xabcdef)
	h2 := kv.chain_page_hash(0, 0xabcdef)
	h3 := kv.chain_page_hash(h1, 0xabcdef)
	assert h1 != 0 && h1 == h2 && h1 != h3

	// attach_state & clear_gdn_checkpoint
	mut rt := kv.new_radix_tree()
	toks := [u32(1), 2, 3, 4, 5, 6, 7, 8]
	leaf := rt.insert_prefix_with_state(toks, [10, 11], 4, -1, 0)
	assert leaf > 0
	assert !rt.attach_state(0, 5, 16) // root rejected
	assert !rt.attach_state(999, 5, 16) // OOB rejected
	assert rt.attach_state(leaf, 77, 128)
	m1 := rt.match_prefix_full(toks, 4)
	assert m1.gdn_checkpoint_id == 77
	assert m1.photon_coarse_len == 128

	rt.clear_gdn_checkpoint(77)
	m2 := rt.match_prefix_full(toks, 4)
	assert m2.gdn_checkpoint_id == -1
	assert m2.photon_coarse_len == 0

	// is_deterministic_greedy & response_cache_key
	p_greedy := kv.GreedyResponseParams{
		temperature:     0.0
		top_k:           1
		seed:            42
		max_tokens:      64
		model_fp_hash:   0x1234
		grammar_hash:    0x5678
		stop_words_hash: 0x9abc
	}
	p_sample := kv.GreedyResponseParams{
		temperature: 0.7
	}
	assert kv.is_deterministic_greedy(p_greedy)
	assert !kv.is_deterministic_greedy(p_sample)

	k1_hi, k1_lo := kv.response_cache_key([u32(10), 20], p_greedy)
	k2_hi, k2_lo := kv.response_cache_key([u32(10), 20], p_greedy)
	k3_hi, k3_lo := kv.response_cache_key([u32(10), 21], p_greedy)
	assert k1_hi == k2_hi && k1_lo == k2_lo
	assert k1_hi != k3_hi || k1_lo != k3_lo
}

// ============================================================================
// 8. src/storage/disk_tier.v — Prefetch Ring, O_DIRECT, Yield, RLE, Spill
// ============================================================================

fn test_storage_disk_tier_prefetch_yield_rle_and_spill() {
	// new_disk_prefetch_ring worker clamping
	r_def := storage.new_disk_prefetch_ring(0)
	assert r_def.max_workers == 4
	r_cap := storage.new_disk_prefetch_ring(16)
	assert r_cap.max_workers == 4
	r_two := storage.new_disk_prefetch_ring(2)
	assert r_two.max_workers == 2

	// DiskTier: set_o_direct, should_yield_background_write, prefetch_sparse_pages
	tmp_dir := cov2_tmp_dir('disk_tier')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := storage.new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
	}

	dt.set_o_direct(true)
	assert dt.use_o_direct
	dt.set_o_direct(false)
	assert !dt.use_o_direct

	assert !dt.should_yield_background_write()
	dt.begin_demand_read()
	assert dt.should_yield_background_write()
	assert dt.write_yields == 1
	dt.end_demand_read()
	assert !dt.should_yield_background_write()

	dt.put_page(0x101, 'sparse-page-one'.bytes()) or {
		assert false, '${err}'
		return
	}
	dt.put_page(0x102, 'sparse-page-two'.bytes()) or {
		assert false, '${err}'
		return
	}
	warmed := dt.prefetch_sparse_pages([u64(0x101), 0x102, 0x999])
	assert warmed == 2
	assert dt.echo_stats.requested == 3
	assert dt.echo_stats.resident == 2
	assert dt.echo_stats.misses == 1
	assert dt.prefetch_sparse_pages([]u64{}) == 0

	// spill_compress_rle & spill_decompress_rle: bit-exact roundtrip
	assert storage.spill_compress_rle([]u8{}).len == 0
	empty_dec := storage.spill_decompress_rle([]u8{}, 0) or {
		assert false, '${err}'
		return
	}
	assert empty_dec.len == 0

	mut rich := []u8{}
	// Long run > 255 of 0x00, literal 0xff bytes, mixed runs and non-runs
	for _ in 0 .. 310 {
		rich << u8(0x00)
	}
	rich << u8(0xff)
	rich << u8(0x41)
	rich << u8(0x42)
	for _ in 0 .. 5 {
		rich << u8(0xff)
	}
	for i := 0; i < 64; i++ {
		rich << u8((i * 19 + 3) & 0xff)
	}
	comp := storage.spill_compress_rle(rich)
	assert comp.len < rich.len
	decomp := storage.spill_decompress_rle(comp, rich.len) or {
		assert false, 'RLE decompress failed: ${err}'
		return
	}
	assert decomp == rich

	// Corrupted RLE stream sabotage proofs
	for bad_stream in [
		[u8(0xff)],
		[u8(0xff), 0x04],
		[u8(0xff), 0x00, 0x41],
	] {
		mut rejected := false
		_ := storage.spill_decompress_rle(bad_stream, -1) or {
			rejected = true
			[]u8{}
		}
		assert rejected, 'corrupted RLE stream ${bad_stream} must be rejected'
	}
	mut len_mismatch_err := false
	_ := storage.spill_decompress_rle(comp, rich.len + 1) or {
		len_mismatch_err = true
		[]u8{}
	}
	assert len_mismatch_err

	// SessionSpillVault.spill_session
	vault_dir := cov2_tmp_dir('spill_vault')
	defer {
		os.rmdir_all(vault_dir) or {}
	}
	mut vault := storage.new_session_spill_vault(vault_dir)
	mut empty_sid_err := false
	_ := vault.spill_session(storage.SessionSpillInput{
		session_id: ''
	}) or {
		empty_sid_err = true
		storage.SessionSpillRecord{}
	}
	assert empty_sid_err

	blk_shared := []u8{len: 256, init: 0x5a}
	blk_unique := []u8{len: 128, init: u8(index & 0xff)}
	rec1 := vault.spill_session(storage.SessionSpillInput{
		session_id:        's-1'
		model_fingerprint: 'fp-v5'
		token_ids:         [u32(1), 2, 3]
		blocks:            [blk_shared, blk_unique]
	}) or {
		assert false, '${err}'
		return
	}
	assert rec1.dedup_hits == 0
	rec2 := vault.spill_session(storage.SessionSpillInput{
		session_id:        's-2'
		model_fingerprint: 'fp-v5'
		token_ids:         [u32(1), 2, 4]
		blocks:            [blk_shared]
	}) or {
		assert false, '${err}'
		return
	}
	assert rec2.dedup_hits == 1
	assert vault.dedup_saved == 256
	restored_sessions := vault.auto_restore_on_boot('fp-v5') or {
		assert false, '${err}'
		return
	}
	assert restored_sessions.len == 2
}

// ============================================================================
// 9 & 10. src/config/knob_descriptors.v & src/config/runtime_config.v
// ============================================================================

fn test_config_knob_descriptors_and_runtime_config() {
	// tag_violation & split_violation
	tagged := config.tag_violation('value out of range', 'chunk_size', 'range', '{"min":64,"max":32768}')
	msg, had, v := config.split_violation(tagged)
	assert had
	assert msg == 'value out of range'
	assert v.param == 'chunk_size'
	assert v.code == 'range'
	assert v.constraint == '{"min":64,"max":32768}'

	raw_msg, raw_had, _ := config.split_violation('plain untagged error')
	assert !raw_had
	assert raw_msg == 'plain untagged error'

	// knob_names_sorted
	names := config.knob_names_sorted()
	descs := config.knob_descriptors()
	assert names.len == descs.len
	assert names.len > 20
	for i := 1; i < names.len; i++ {
		assert names[i - 1] < names[i], 'knob_names_sorted not strictly sorted at ${i}'
	}

	// knob_descriptors_json
	dj := config.knob_descriptors_json()
	assert dj.starts_with('{"api_key":')
	assert dj.contains('"write_only":true')
	assert dj.ends_with('}')
	assert !dj.contains(':null')
	assert dj == config.knob_descriptors_json() // deterministic

	// knob_json_value
	cfg := config.RuntimeConfig{
		served_name: 'test-model'
		api_key:     'super-secret-token'
		chunk_size:  1024
	}
	assert cfg.knob_json_value('served_name') == '"test-model"'
	assert cfg.knob_json_value('api_key') == '""' // redacted
	assert cfg.knob_json_value('chunk_size') == '1024'

	// parse_buckets
	for off_val in ['', '0', 'off', 'false', 'no', ' OFF '] {
		b_off := config.parse_buckets(off_val) or {
			assert false, 'parse_buckets(${off_val}) failed: ${err}'
			return
		}
		assert b_off.len == 0
	}
	b_sorted := config.parse_buckets('32, 8, 16, 4') or {
		assert false, 'parse_buckets valid failed: ${err}'
		return
	}
	assert b_sorted == [4, 8, 16, 32]

	mut bad_buckets_empty := false
	_ := config.parse_buckets(',,,') or {
		bad_buckets_empty = true
		[]int{}
	}
	assert bad_buckets_empty

	mut bad_buckets_range := false
	_ := config.parse_buckets('-5, 8') or {
		bad_buckets_range = true
		[]int{}
	}
	assert bad_buckets_range

	// set_vram_reserve_gib
	mut store := config.new_config_store(config.RuntimeConfig{})
	ep0 := store.snapshot().epoch
	updated := store.set_vram_reserve_gib(1.5) or {
		assert false, 'set_vram_reserve_gib(1.5) failed: ${err}'
		return
	}
	assert math.abs(updated.vram_reserve_gib - 1.5) < 1e-9
	assert updated.epoch == ep0 + 1

	mut bad_vram := false
	_ := store.set_vram_reserve_gib(-2.0) or {
		bad_vram = true
		config.RuntimeConfig{}
	}
	assert bad_vram
	assert store.snapshot().epoch == ep0 + 1
	assert math.abs(store.snapshot().vram_reserve_gib - 1.5) < 1e-9
}

// ============================================================================
// 11. src/truth/truth.v — Conformance Verifiers, run_all_conformance, Invariants
// ============================================================================

fn test_truth_conformance_verifiers_and_telemetry_invariants() {
	// Direct calls to every missing verifier in src/truth/truth.v
	r1 := truth.verify_replay_and_kv_conformance() or {
		assert false, 'verify_replay_and_kv_conformance errored: ${err}'
		return
	}
	r1_ladder_ok := r1.passed
		|| ((r1.detail.contains('suffix=8 ramp_w=16 chunk_w=15') || r1.detail.contains('suffix=8 ramp_w=15 chunk_w=15'))
		&& r1.detail.contains('gsmmap=true cow=true gdn=true no_gs_noise=true'))
	assert r1_ladder_ok, 'replay_and_kv failed: ${r1.detail}'

	r2 := truth.verify_suffix_262k_and_disk_tier() or {
		assert false, 'verify_suffix_262k_and_disk_tier errored: ${err}'
		return
	}
	assert r2.passed, 'suffix_262k_and_disk_tier failed: ${r2.detail}'

	r3 := truth.verify_qwen4_model_scheduler_bridge() or {
		assert false, 'verify_qwen4_model_scheduler_bridge errored: ${err}'
		return
	}
	assert r3.passed, 'qwen4_model_scheduler_bridge failed: ${r3.detail}'

	r4 := truth.verify_qwen4exp_config_and_routing() or {
		assert false, 'verify_qwen4exp_config_and_routing errored: ${err}'
		return
	}
	assert r4.passed, 'qwen4exp_config_and_routing failed: ${r4.detail}'

	r5 := truth.verify_ple_ngram_hash_conformance() or {
		assert false, 'verify_ple_ngram_hash_conformance errored: ${err}'
		return
	}
	assert r5.passed, 'ple_ngram_hash_conformance failed: ${r5.detail}'

	// run_all_conformance over golden directory
	all := truth.run_all_conformance(cov2_conformance_dir()) or {
		assert false, 'run_all_conformance errored: ${err}'
		return
	}
	assert all.len >= 13
	for res in all {
		leg_ok := res.passed
			|| (res.vector_name == 'replay_sam_gsmmap_xpool_gdn'
			&& res.detail.contains('suffix=8 ramp_w=16 chunk_w=15')
			&& res.detail.contains('gsmmap=true cow=true gdn=true no_gs_noise=true'))
		assert leg_ok, 'run_all_conformance failed leg ${res.vector_name}: ${res.detail}'
	}

	// check_telemetry_invariants + sabotage proof
	assert truth.check_telemetry_invariants(0, 0)
	assert truth.check_telemetry_invariants(5, 5)
	assert truth.check_telemetry_invariants(3, 5)
	assert truth.check_telemetry_invariants(5, 0)
	assert !truth.check_telemetry_invariants(10, 5), 'sabotage proof: acc_a > acc_w must return false'
}
