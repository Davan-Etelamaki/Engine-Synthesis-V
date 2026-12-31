// KV prefix ring, session spill vault, 210k compaction, quorum consensus,
// multimodal radix isolation, host KV stream pool, and disk-tier io_uring tests.
module integration

import cognition.consensus
import config
import kv.codecs
import kv.core
import kv.gdn
import math
import model.qwen4.infra
import net.http
import os
import server.http as srv_http
import storage

fn test_d5_17_lock_free_mailbox_and_contended_link_optimizer() {
	// 1. Lock-free GPU<->CPU mailbox: FIFO post/poll/complete/wait + overflow & out-of-order sabotage.
	mut mb := infra.new_gpu_cpu_mailbox(2)
	s1 := mb.ha_post(.moe_route, 4, [1, 7], 3) or { panic('ha_post 1 failed: ${err}') }
	s2 := mb.ha_post(.moe_combine, 4, [1, 7], 3) or { panic('ha_post 2 failed: ${err}') }
	assert s1 == 1 && s2 == 2
	// Ring capacity=2: third post before ack MUST fail and increment overruns.
	if _ := mb.ha_post(.moe_route, 5, [2], 1) {
		assert false, 'full mailbox ring must reject overrun'
	}
	assert mb.overruns == 1
	// Sabotage: out-of-order completion seq=2 before seq=1 MUST fail.
	if _ := mb.ha_complete(2, 0) {
		assert false, 'out-of-order ha_complete must fail'
	}
	// Sabotage: ha_wait before completion times out cleanly without sleeping.
	if _ := mb.ha_wait(s1, 4) {
		assert false, 'uncompleted ha_wait must time out'
	}
	nxt := mb.ha_poll_next() or { panic('expected pending slot') }
	assert nxt.seq == s1 && nxt.op == .moe_route
	mb.ha_complete(s1, 0) or { panic('ha_complete s1 failed: ${err}') }
	st1 := mb.ha_wait(s1, 4) or { panic('ha_wait s1 failed: ${err}') }
	assert st1 == 0

	// 2. Contended-link CPU-vs-GPU MoE miss optimizer: light token miss -> CPU under high PCIe contention, heavy -> GPU.
	params := infra.ContendedLinkParams{
		pcie_bw_gbps:         32.0
		cpu_bw_gbps:          60.0
		expert_bytes:         16 * 1024 * 1024
		active_pcie_streams:  8
		cpu_flops_per_tok_us: 15.0
		gpu_flops_per_tok_us: 1.0
	}
	decs := infra.optimize_contended_moe_miss(params, [3, 9], [2, 512])
	assert decs.len == 2
	assert decs[0].target == .cpu_execute
	assert decs[1].target == .gpu_fetch
}

fn test_d7_10_prefix_ring_scatter_gather_write_behind_and_pagestamp() {
	// 1. Double-buffered 22.5 MiB prefix ring pack/unpack across alternating slots + digest sabotage.
	mut ring := core.new_prefix_ring_with_slots(core.prefix_ring_slot_bytes, 2)
	toks := [u32(11), 22, 33, 44]
	kv_in := [[u8(1), 2, 3, 4], [u8(5), 6, 7]]
	ssm_in := [[u8(9), 10]]
	sid0, dhi, dlo := ring.pack_all_layers(toks, 77, kv_in, ssm_in) or {
		panic('pack_all_layers 0 failed: ${err}')
	}
	assert sid0 == 0 && ring.active_slot == 1
	sid1, _, _ := ring.pack_all_layers([u32(99)], 77, kv_in, ssm_in) or {
		panic('pack_all_layers 1 failed: ${err}')
	}
	assert sid1 == 1 && ring.active_slot == 0
	kv_out, ssm_out := ring.unpack_all_layers(sid0, dhi, dlo) or {
		panic('unpack_all_layers 0 failed: ${err}')
	}
	assert kv_out == kv_in && ssm_out == ssm_in
	// Sabotage: wrong digest rejected.
	if _, _ := ring.unpack_all_layers(sid0, dhi ^ 1, dlo) {
		assert false, 'wrong 128-bit digest must fail unpack'
	}

	// 2. PageStamp provenance + BranchWriteBehindQueue fence cancellation & recycled-page rejection.
	mut prov := core.new_page_provenance_table()
	st_a := prov.issue_stamp(10)
	st_b := prov.issue_stamp(11)
	st_c := prov.issue_stamp(12)
	assert prov.verify_stamp(st_a)
	mut wb := core.new_branch_write_behind_queue()
	_ = wb.enqueue(100, 1, st_a, [u8(1), 2]) // valid
	_ = wb.enqueue(101, 2, st_b, [u8(3), 4]) // will be cancelled by fence
	_ = wb.enqueue(102, 3, st_c, [u8(5), 6]) // page 12 will be recycled before drain
	wb.cancel_fence(101)
	_ = prov.issue_stamp(12) // recycle page 12 -> st_c is now stale!
	assert !prov.verify_stamp(st_c)
	ready := wb.drain_valid(&prov)
	assert ready.len == 1 && ready[0].stamp == st_a
	assert wb.committed_count == 1 && wb.cancelled_count == 2
}

fn test_d7_11_session_spill_q4state_vault_o_direct_snap_and_boot_replay() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_v1_test_d7_11')
	os.mkdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	// 1. Live SessionSpill with GPU block dedup + RLE + SIGTERM drain + fingerprint-filtered boot restore.
	mut vault := storage.new_session_spill_vault(tmp_dir)
	shared_blk := []u8{len: 256, init: u8(0xaa)}
	uniq_blk := []u8{len: 128, init: u8(index & 0xff)}
	n_drained := vault.drain_on_sigterm([
		storage.SessionSpillInput{
			session_id:        'sess-a'
			model_fingerprint: 'fp-v1'
			token_ids:         [u32(1), 2, 3]
			blocks:            [shared_blk, uniq_blk]
		},
		storage.SessionSpillInput{
			session_id:        'sess-b'
			model_fingerprint: 'fp-v1'
			token_ids:         [u32(1), 2, 4]
			blocks:            [shared_blk]
		},
		storage.SessionSpillInput{
			session_id:        'sess-old'
			model_fingerprint: 'fp-old-model'
			token_ids:         [u32(9)]
			blocks:            [uniq_blk]
		},
	]) or { panic('drain_on_sigterm failed: ${err}') }
	assert n_drained == 3
	assert vault.dedup_saved == u64(shared_blk.len + uniq_blk.len)
	restored := vault.auto_restore_on_boot('fp-v1') or { panic('auto_restore_on_boot failed: ${err}') }
	assert restored.len == 2
	for r in restored {
		assert r.model_fingerprint == 'fp-v1'
		assert r.reconstructed[0] == shared_blk
	}

	// 2. .q4state strict-fingerprint vault + sabotage on model_fp, tool_fp, release_tag, and payload bit-flip.
	q4s_path := os.join_path(tmp_dir, 'session.q4state')
	toks := [u32(10), 20, 30]
	payload := []u8{len: 512, init: u8((index * 7) & 0xff)}
	storage.write_q4state_vault(q4s_path, 'model-sha-1', 'tool-sha-1', 'rel-2.0', toks, payload) or {
		panic('write_q4state_vault failed: ${err}')
	}
	rtoks, rpay := storage.read_q4state_vault_checked(q4s_path, 'model-sha-1', 'tool-sha-1', 'rel-2.0') or {
		panic('read_q4state_vault_checked failed: ${err}')
	}
	assert rtoks == toks && rpay == payload
	if _, _ := storage.read_q4state_vault_checked(q4s_path, 'model-sha-WRONG', 'tool-sha-1', 'rel-2.0') {
		assert false, 'model_fp mismatch must fail'
	}
	if _, _ := storage.read_q4state_vault_checked(q4s_path, 'model-sha-1', 'tool-sha-WRONG', 'rel-2.0') {
		assert false, 'tool_fp mismatch must fail'
	}
	if _, _ := storage.read_q4state_vault_checked(q4s_path, 'model-sha-1', 'tool-sha-1', 'rel-WRONG') {
		assert false, 'release_tag mismatch must fail'
	}
	mut bad_q4s := os.read_bytes(q4s_path) or { panic('read q4s failed') }
	bad_q4s[bad_q4s.len - 5] ^= u8(0x80)
	os.write_file_array(q4s_path, bad_q4s) or { panic('write bad q4s failed') }
	if _, _ := storage.read_q4state_vault_checked(q4s_path, 'model-sha-1', 'tool-sha-1', 'rel-2.0') {
		assert false, '1-bit payload corruption in .q4state must fail'
	}

	// 3. Checked O_DIRECT 16 MiB snapshot round-trip + corruption sabotage.
	snap_path := os.join_path(tmp_dir, 'snap.odir')
	_ = storage.write_o_direct_snapshot_checked(snap_path, payload) or {
		panic('write_o_direct_snapshot_checked failed: ${err}')
	}
	got_snap := storage.read_o_direct_snapshot_checked(snap_path) or {
		panic('read_o_direct_snapshot_checked failed: ${err}')
	}
	assert got_snap == payload
	mut bad_snap := os.read_bytes(snap_path) or { panic('read snap failed') }
	bad_snap[60] ^= u8(0x04)
	os.write_file_array(snap_path, bad_snap) or { panic('write bad snap failed') }
	if _ := storage.read_o_direct_snapshot_checked(snap_path) {
		assert false, 'corrupt O_DIRECT snapshot must fail'
	}

	// 4. Harness prefix boot replay on DiskTier.
	dt_dir := os.join_path(tmp_dir, 'dt')
	mut dt := storage.new_disk_tier(dt_dir, 16)
	defer {
		dt.close_all()
	}
	dt.write_page(u64(0xdeadbeef), payload) or { panic('write_page failed: ${err}') }
	warmed := dt.replay_harness_prefixes_on_boot([u64(0xdeadbeef), u64(0xcafebabe)])
	assert warmed == 1
}

// D4-14: Per-pass GDN/QSA state pool isolation, rollback, & prefix-cache invalidation key.
fn test_d4_14_loop_pass_state_pool_isolation_and_cache_key() {
	mut pool := gdn.new_loop_pass_state_pool(2, 4, 65536, 8) or { panic('${err}') }
	s0_p0 := pool.touch_pass(0, 0, 16, u64(0x1111)) or { panic('${err}') }
	s0_p1 := pool.touch_pass(0, 1, 16, u64(0x2222)) or { panic('${err}') }
	s1_p0 := pool.touch_pass(1, 0, 32, u64(0x3333)) or { panic('${err}') }
	// Invariant: distinct (slot, pass) pairs have disjoint QSA page offsets and isolated checksums.
	assert s0_p0.qsa_page_offset != s0_p1.qsa_page_offset
	assert s0_p0.qsa_page_offset != s1_p0.qsa_page_offset
	assert (pool.get_pass(0, 0) or { panic('${err}') }).checksum == u64(0x1111)
	assert (pool.get_pass(0, 1) or { panic('${err}') }).checksum == u64(0x2222)

	// Rollback from pass 1 clears passes 1..3 while preserving pass 0 intact.
	cleared := pool.rollback_slot(0, 1) or { panic('${err}') }
	assert cleared == 3
	assert (pool.get_pass(0, 0) or { panic('${err}') }).dirty
	assert !(pool.get_pass(0, 1) or { panic('${err}') }).dirty

	// Adversarial/sabotage: out-of-range slot or pass must fail.
	if _ := pool.touch_pass(2, 0, 1, 0) {
		assert false, 'out-of-range slot_id must fail'
	}
	if _ := pool.touch_pass(0, 4, 1, 0) {
		assert false, 'out-of-range pass_idx must fail'
	}

	// Prefix-cache invalidation key changes whenever passes, omega, or sidecar hash changes.
	k1 := gdn.loop_adapter_cache_key(2, 0.5, 'hash_a')
	k2 := gdn.loop_adapter_cache_key(3, 0.5, 'hash_a')
	k3 := gdn.loop_adapter_cache_key(2, 0.75, 'hash_a')
	k4 := gdn.loop_adapter_cache_key(2, 0.5, 'hash_b')
	assert k1 != k2 && k1 != k3 && k1 != k4
}

// 210K Live-Calibrated Watermark-Quantized Stale-Reasoning Compaction +
//        DeepConf Confidence Stats + Hollow & Unclosed-Tool-Call Guards.
fn test_w5_03_210k_compaction_deepconf_and_guards() {
	// 1. BoundedTokenCalibrationTracker: live EMA, [1.5, 6.0] clamping, and bounded LRU eviction.
	mut cal := codecs.new_bounded_token_calibration_tracker(3)
	assert math.abs(cal.get_chars_per_token('conv-a') - 3.5) < 1e-9
	c1 := cal.observe('conv-a', 4000, 1000) // raw = 4.0
	assert math.abs(c1 - 4.0) < 1e-9
	c2 := cal.observe('conv-a', 2000, 1000) // EMA = 0.75*4.0 + 0.25*2.0 = 3.5
	assert math.abs(c2 - 3.5) < 1e-9
	// Clamping adversarial bounds: [1.5, 6.0].
	assert math.abs(cal.observe('conv-low', 100, 1000) - 1.5) < 1e-9
	assert math.abs(cal.observe('conv-high', 10000, 100) - 6.0) < 1e-9
	assert cal.len() == 3
	// Touch conv-a so conv-low becomes oldest; inserting conv-new must evict conv-low.
	_ = cal.get_chars_per_token('conv-a')
	_ = cal.observe('conv-new', 3000, 1000)
	assert cal.len() == 3
	assert !cal.contains('conv-low')
	assert cal.contains('conv-a') && cal.contains('conv-high') && cal.contains('conv-new')
	assert cal.estimate_tokens('conv-new', 300) == 100

	// 2. BoundedWatermarkTracker + step-8 quantized_message_watermarks.
	assert codecs.quantized_message_watermarks(1, 25, 8) == [8, 16, 24]
	assert codecs.quantized_message_watermarks(9, 25, 8) == [16, 24]
	assert codecs.quantized_message_watermarks(17, 20, 8).len == 0
	mut wmt := codecs.new_bounded_watermark_tracker(2)
	assert wmt.advance('s1', 8) == 8
	assert wmt.advance('s1', 4) == 8 // monotonic: never regresses
	assert wmt.advance('s2', 16) == 16
	assert wmt.advance('s3', 24) == 24 // evicts s1
	assert wmt.len() == 2 && !wmt.contains('s1') && wmt.get('s2') == 16 && wmt.get('s3') == 24

	// 3. compact_stale_reasoning_210k: strict preservation of msgs[0] AND msgs[first_user_idx],
	//    stale reasoning compaction, oversized tool truncation (head 1000 + marker + tail 800),
	//    and untouched recent tail.
	sys_prompt := 'SYSTEM_ANCHOR_V1: You are a rigorous systems engineer.'
	task_prompt := 'TASK_ANCHOR_V1: <think>adversarial think inside task prompt must stay byte-identical</think> Solve X.'
	long_reason := 'step '.repeat(200)
	big_tool_head := 'H'.repeat(1000)
	big_tool_mid := 'M'.repeat(3200)
	big_tool_tail := 'T'.repeat(800)
	big_tool_body := big_tool_head + big_tool_mid + big_tool_tail
	assert big_tool_body.len == 5000

	mut msgs := []codecs.CompactionMessage210k{}
	msgs << codecs.CompactionMessage210k{
		role:    'system'
		content: sys_prompt
		tokens:  20000
	}
	msgs << codecs.CompactionMessage210k{
		role:    'user'
		content: task_prompt
		tokens:  20000
	}
	// Indices 2..7: stale turns eligible at watermark=8.
	msgs << codecs.CompactionMessage210k{
		role:              'assistant'
		content:           '<think>${long_reason}</think>Final answer 2.'
		reasoning_content: long_reason
		tokens:            25000
	}
	msgs << codecs.CompactionMessage210k{
		role:    'tool'
		content: big_tool_body
		tokens:  25000
	}
	msgs << codecs.CompactionMessage210k{
		role:    'user'
		content: 'Follow-up 4'
		tokens:  15000
	}
	msgs << codecs.CompactionMessage210k{
		role:              'assistant'
		content:           '<think>${long_reason}</think>Final answer 5.'
		reasoning_content: long_reason
		tokens:            25000
	}
	msgs << codecs.CompactionMessage210k{
		role:    'tool'
		content: big_tool_body
		tokens:  25000
	}
	msgs << codecs.CompactionMessage210k{
		role:    'user'
		content: 'Follow-up 7'
		tokens:  15000
	}
	// Indices 8..13: recent turns (including keep_recent_msgs=4 tail).
	for i := 8; i < 14; i++ {
		msgs << codecs.CompactionMessage210k{
			role:              if i % 2 == 0 { 'assistant' } else { 'tool' }
			content:           if i % 2 == 0 {
				'<think>${long_reason}</think>Recent ${i}.'
			} else {
				big_tool_body
			}
			reasoning_content: if i % 2 == 0 { long_reason } else { '' }
			tokens:            5000
		}
	}

	res := codecs.compact_stale_reasoning_210k(msgs, codecs.Compaction210kConfig{
		max_context_tokens:  210000
		trigger_tokens:      168000
		target_tokens:       126000
		watermark_step_msgs: 8
		keep_recent_msgs:    4
		chars_per_token:     3.5
	})
	assert res.compacted
	assert res.applied_watermark == 8
	assert res.first_user_idx == 1
	// Mandatory proof: msgs[0] AND msgs[first_user_idx] are byte-identical!
	assert res.messages[0].content == sys_prompt
	assert res.messages[0].reasoning_content == ''
	assert res.messages[1].content == task_prompt
	assert res.messages[1].reasoning_content == ''
	assert res.kv_prefix_retention_pct >= 99.9
	// Stale assistant reasoning compacted while visible answer survives.
	assert res.messages[2].reasoning_content == '[reasoning compacted]'
	assert res.messages[2].content == '<think>[reasoning compacted]</think>Final answer 2.'
	// Oversized tool output truncated to head 1000 + marker + tail 800.
	assert res.messages[3].content.starts_with(big_tool_head)
	assert res.messages[3].content.ends_with(big_tool_tail)
	assert res.messages[3].content.contains('...[compacted 3200 chars]...')
	assert res.compacted_reasoning_cnt >= 4
	assert res.truncated_tool_cnt == 2
	assert res.saved_chars > 8000
	// Recent tail messages (>= watermark 8) remain byte-identical untouched.
	assert res.messages[12].content == msgs[12].content
	assert res.messages[13].content == msgs[13].content

	// Negative control: below trigger must NOT compact.
	res_low := codecs.compact_stale_reasoning_210k(msgs, codecs.Compaction210kConfig{
		max_context_tokens: 210000
		trigger_tokens:     999999
	})
	assert !res_low.compacted && res_low.reason == 'below_210k_trigger'

	// 4. is_hollow_completion detector.
	h_empty, r_empty := codecs.is_hollow_completion('   \n\t  ', '', 0)
	assert h_empty && r_empty == 'empty_completion'
	h_reason, r_reason := codecs.is_hollow_completion('<think>deep thoughts</think>   ', 'deep thoughts', 0)
	assert h_reason && r_reason == 'reasoning_only_no_visible_answer'
	h_unclosed, r_unclosed := codecs.is_hollow_completion('<think>never closed thought', '', 0)
	assert h_unclosed && r_unclosed == 'reasoning_only_no_visible_answer'
	h_stub, r_stub := codecs.is_hollow_completion('... ---', '', 0)
	assert h_stub && r_stub == 'non_alphanumeric_stub'
	h_ok, _ := codecs.is_hollow_completion('<think>ok</think>42', 'ok', 0)
	assert !h_ok
	h_tool, _ := codecs.is_hollow_completion('', 'calling tool', 1)
	assert !h_tool

	// 5. extract_deepconf_stats: pre-</think> mean confidence + bottom-10% sliding window + post-think isolation sabotage.
	mut lps := []f32{len: 28, init: f32(-0.1)}
	// Inject a 4-token low-confidence dip inside pre-</think> (indices 8..11).
	for idx := 8; idx < 12; idx++ {
		lps[idx] = f32(-2.0)
	}
	// Inject catastrophic -9.0 logprobs AFTER </think> (indices 20..27).
	for idx := 20; idx < 28; idx++ {
		lps[idx] = f32(-9.0)
	}
	dc := codecs.extract_deepconf_stats(lps, 20, 4)
	assert dc.pre_think_count == 20
	expected_mean_lp := (16.0 * (-0.1) + 4.0 * (-2.0)) / 20.0
	assert math.abs(dc.pre_think_mean_lp - expected_mean_lp) < 1e-5
	assert math.abs(dc.pre_think_mean_conf - math.exp(expected_mean_lp)) < 1e-5
	// Window size 4 over 20 tokens -> 17 windows; bottom 10% = ceil(1.7) = 2 worst windows.
	assert dc.window_count == 17
	assert dc.bottom10_window_lp < dc.pre_think_mean_lp
	assert dc.bottom10_conf < dc.pre_think_mean_conf
	// Sabotage proof: mutating post-</think> tokens must NOT affect pre-</think> DeepConf stats.
	mut lps_sab := lps.clone()
	for idx := 20; idx < 28; idx++ {
		lps_sab[idx] = f32(-0.001)
	}
	dc_sab := codecs.extract_deepconf_stats(lps_sab, 20, 4)
	assert math.abs(dc.pre_think_mean_lp - dc_sab.pre_think_mean_lp) < 1e-12
	assert math.abs(dc.bottom10_window_lp - dc_sab.bottom10_window_lp) < 1e-12

	// 6. count_unclosed_tool_calls_outside_code: ignores fenced code blocks, catches real unclosed tags.
	fenced_only := 'Example:\n```xml\n<tool_call>{"name":"read_file"}\n```\nDone.'
	u0, o0 := codecs.count_unclosed_tool_calls_outside_code(fenced_only)
	assert u0 == 0 && o0 == 0
	closed_outside := '<tool_call>{"name":"ls"}</tool_call>'
	u1, o1 := codecs.count_unclosed_tool_calls_outside_code(closed_outside)
	assert u1 == 0 && o1 == 1
	mixed_real_unclosed := '```xml\n<tool_call>fake inside fence\n```\nReal: <tool_call>{"name":"bash","args":{"cmd":"ls"}}'
	u2, o2 := codecs.count_unclosed_tool_calls_outside_code(mixed_real_unclosed)
	assert u2 == 1 && o2 == 1
	double_unclosed := '<tool_call>a <tool_call>b'
	u3, o3 := codecs.count_unclosed_tool_calls_outside_code(double_unclosed)
	assert u3 == 2 && o3 == 2

	// 7. Route wiring: /compact with strategy=210k_stale_reasoning + live calibration.
	mut cs := config.new_config_store(config.RuntimeConfig{ max_seq_len: 210000, page_size: 256 })
	mut pt := core.new_page_table(16, 256, true, false)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{ dry_run: true })
	req_210k := '{"session_id":"sess-w503","strategy":"210k_stale_reasoning","max_context_tokens":210000,"trigger_ratio":0.50,"target_ratio":0.30,"keep_recent_turns":4,"prompt_chars":4000,"prompt_tokens":1000,"messages":[{"role":"system","content":"SYS_KEEP","tokens":20000},{"role":"user","content":"TASK_KEEP","tokens":20000},{"role":"assistant","content":"<think>${long_reason}</think>A2","reasoning_content":"${long_reason}","tokens":20000},{"role":"tool","content":"${big_tool_body}","tokens":20000},{"role":"user","content":"U4","tokens":10000},{"role":"assistant","content":"A5","tokens":10000},{"role":"user","content":"U6","tokens":10000},{"role":"assistant","content":"A7","tokens":10000},{"role":"user","content":"U8","tokens":5000},{"role":"assistant","content":"A9","tokens":5000},{"role":"user","content":"U10","tokens":5000},{"role":"assistant","content":"A11","tokens":5000}]}'
	resp_210k := h.handle_compact_continuation(http.Request{
		method: .post
		data:   req_210k
	})
	assert resp_210k.status() == .ok
	assert resp_210k.body.contains('"strategy":"210k_stale_reasoning"')
	assert resp_210k.body.contains('"compacted":true')
	assert resp_210k.body.contains('"applied_watermark":8')
	assert resp_210k.body.contains('"kv_prefix_retention_pct":100.00')
	assert resp_210k.body.contains('"SYS_KEEP"')
	assert resp_210k.body.contains('"TASK_KEEP"')
	assert resp_210k.body.contains('"unclosed_tool_calls":0')
}

// Minimum Bayes Risk (MBR) Test-Time Scaling +
// Unified Quorum-2 Semantic Consensus Integration.
fn test_w5_04_ncm_mbr_and_unified_quorum2_consensus() {
	// 1. NCM §4.5 MBR mathematical invariants (symmetry, unit diagonal, exact utility)
	//    + sabotage proving outlier hallucination loses to consensus cluster on both F1 and ROUGE-L.
	cands := [
		'The optimal batch size is 32 for 80GB VRAM',
		'Optimal batch size for 80GB VRAM is 32',
		'For 80GB VRAM the optimal batch size is 32',
		'Purple elephants dance silently across Mars',
	]
	for metric in [consensus.MbrMetric.f1, consensus.MbrMetric.rouge_l] {
		res := consensus.mbr_select_candidate(cands, metric)
		k := cands.len
		assert res.similarity_matrix.len == k
		assert res.utility_scores.len == k
		for i := 0; i < k; i++ {
			// Exact unit diagonal S[i,i] == 1.0.
			assert math.abs(res.similarity_matrix[i][i] - 1.0) < 1e-12
			mut row_sum := 0.0
			for j := 0; j < k; j++ {
				// Exact pairwise symmetry S[i,j] == S[j,i].
				assert math.abs(res.similarity_matrix[i][j] - res.similarity_matrix[j][i]) < 1e-12
				assert res.similarity_matrix[i][j] >= 0.0 && res.similarity_matrix[i][j] <= 1.0
				row_sum += res.similarity_matrix[i][j]
			}
			// Exact utility U[i] == (1/K) * sum_j S[i,j].
			assert math.abs(res.utility_scores[i] - row_sum / f64(k)) < 1e-12
		}
		// Sabotage proof: outlier hallucination (index 3) strictly loses to every consensus member.
		assert res.selected_index in [0, 1, 2]
		assert res.utility_scores[3] < res.utility_scores[0]
		assert res.utility_scores[3] < res.utility_scores[1]
		assert res.utility_scores[3] < res.utility_scores[2]
		assert res.consensus_gap >= 0.0
	}

	// 2. Metric distinction: ROUGE-L captures token order whereas token-F1 is bag-of-words.
	assert math.abs(consensus.mbr_token_f1('alpha beta gamma delta', 'delta gamma beta alpha') - 1.0) < 1e-12
	assert math.abs(consensus.mbr_rouge_l('alpha beta gamma delta', 'delta gamma beta alpha') - 0.25) < 1e-12

	// 3. Exact tie-breaking: lowest index by default, DeepConf confidence when provided.
	disjoint := ['alpha beta', 'gamma delta']
	tie_default := consensus.mbr_select_candidate(disjoint, .f1)
	assert tie_default.selected_index == 0
	assert math.abs(tie_default.consensus_gap) < 1e-12
	tie_deepconf := consensus.mbr_select_candidate_with_conf(disjoint, [0.35, 0.92], .f1)
	assert tie_deepconf.selected_index == 1

	// 4. Unified Quorum-2 + MBR selector:
	//    (a) Quorum-2 semantic agreement wins immediately without MBR fallback.
	q_samples := [
		consensus.CandidateSample{
			index:          0
			text:           'Use  `ls -la`  to inspect'
			deepconf_score: 0.70
		},
		consensus.CandidateSample{
			index:          1
			text:           'use `ls -la` to inspect'
			deepconf_score: 0.88
		},
		consensus.CandidateSample{
			index:          2
			text:           'Completely unrelated hallucination'
			deepconf_score: 0.95
		},
	]
	q_res := consensus.select_best_candidate_quorum_or_mbr(q_samples, consensus.UnifiedConsensusConfig{})
	assert q_res.resolution_path == 'quorum2'
	assert q_res.quorum_reached && q_res.agreement_count == 2
	assert q_res.selected_index == 1 // highest DeepConf within quorum cluster

	//    (b) 3-way split falls back cleanly to NCM MBR + DeepConf (0.00s deterministic, zero LLM arbiter).
	split_samples := [
		consensus.CandidateSample{
			index:          0
			text:           'The server listens on port 8080 by default'
			deepconf_score: 0.82
		},
		consensus.CandidateSample{
			index:          1
			text:           'By default the server listens on port 8080'
			deepconf_score: 0.85
		},
		consensus.CandidateSample{
			index:          2
			text:           'Bananas grow on tropical palm trees'
			deepconf_score: 0.99
		},
	]
	split_res := consensus.select_best_candidate_quorum_or_mbr(split_samples, consensus.UnifiedConsensusConfig{
		metric: .f1
	})
	assert split_res.resolution_path == 'mbr_fallback'
	assert !split_res.quorum_reached && !split_res.quorum_bypassed
	assert split_res.selected_index in [0, 1] // hallucination index 2 loses despite higher confidence!

	//    (c) disable_stuck_quorum anti-loop escape bypasses Quorum-2 into MBR.
	esc_res := consensus.select_best_candidate_quorum_or_mbr(q_samples, consensus.UnifiedConsensusConfig{
		disable_stuck_quorum: true
		metric:               .rouge_l
	})
	assert esc_res.resolution_path == 'mbr_fallback'
	assert esc_res.quorum_bypassed && !esc_res.quorum_reached

	//    (d) Sabotage: two identical hollow completions MUST be rejected and NEVER form a fake Quorum-2!
	hollow_samples := [
		consensus.CandidateSample{
			index:          0
			text:           '<think>stuck in loop</think>   '
			reasoning:      'stuck in loop'
			deepconf_score: 0.99
		},
		consensus.CandidateSample{
			index:          1
			text:           '<think>stuck in loop</think>'
			reasoning:      'stuck in loop'
			deepconf_score: 0.98
		},
		consensus.CandidateSample{
			index:          2
			text:           'Actual non-hollow answer: 42'
			deepconf_score: 0.75
		},
	]
	h_res := consensus.select_best_candidate_quorum_or_mbr(hollow_samples, consensus.UnifiedConsensusConfig{})
	assert h_res.rejected_hollow_count == 2
	assert h_res.resolution_path == 'single_valid'
	assert h_res.selected_index == 2

	// 5. Route wiring: /v1/consensus/select with DeepConf token_logprobs + hollow rejection + MBR fallback.
	mut cs := config.new_config_store(config.RuntimeConfig{ max_seq_len: 210000, page_size: 256 })
	mut pt := core.new_page_table(16, 256, true, false)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{ dry_run: true })
	cons_body := '{"metric":"f1","reject_hollow":true,"candidates":[{"index":0,"text":"<think>hollow</think>","reasoning":"hollow"},{"index":1,"text":"Set page size to 256 tokens","token_logprobs":[-0.1,-0.1,-0.1,-0.1],"think_end_idx":4},{"index":2,"text":"Page size should be set to 256 tokens","token_logprobs":[-0.05,-0.05,-0.05,-0.05],"think_end_idx":4},{"index":3,"text":"Unrelated purple unicorn output","token_logprobs":[-0.01,-0.01,-0.01,-0.01],"think_end_idx":4}]}'
	cons_resp := h.handle_consensus_select(http.Request{
		method: .post
		data:   cons_body
	})
	assert cons_resp.status() == .ok
	assert cons_resp.body.contains('"resolution_path":"mbr_fallback"')
	assert cons_resp.body.contains('"rejected_hollow_count":1')
	assert cons_resp.body.contains('"selected_index":2') || cons_resp.body.contains('"selected_index":1')
	assert !cons_resp.body.contains('"selected_index":3')
}

fn test_multimodal_image_radix_no_wrong_image_collision_and_same_image_hit() {
	// Identical prompt template: 4 text prefix tokens + 4 image placeholder tokens + 4 text suffix tokens.
	// Page size = 4 -> Block 0 = text prefix, Block 1 = image placeholders, Block 2 = text suffix.
	prompt_ids := [u32(101), 102, 103, 104, 151655, 151655, 151655, 151655, 201, 202, 203, 204]
	orig_snapshot := prompt_ids.clone()

	span_img_a := core.RadixImageSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x1111222233334444)
		embeds_f16: [u16(0x3c00), 0x4000, 0x4200, 0x4400]
	}
	// Identical grid dimensions and placeholder tokens, DIFFERENT image bytes.
	span_img_b := core.RadixImageSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x9999aaaabbbbcccc)
		embeds_f16: [u16(0x3c01), 0x4000, 0x4200, 0x4400]
	}
	// Identical grid dimensions and img_hash=0, differing only in a single patch u16 value.
	span_img_c := core.RadixImageSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   0
		embeds_f16: [u16(0x3c00), 0x4000, 0x4200, 0x4401]
	}

	// Verify u64 key encoding sets bit63=1 ONLY on image span tokens and leaves prompt_ids untouched.
	keys_a := core.build_multimodal_radix_keys_u64(prompt_ids, [span_img_a])
	keys_b := core.build_multimodal_radix_keys_u64(prompt_ids, [span_img_b])
	assert prompt_ids == orig_snapshot
	assert keys_a.len == prompt_ids.len && keys_b.len == prompt_ids.len
	for i := 0; i < 4; i++ {
		assert (keys_a[i] & u64(0x8000000000000000)) == 0
		assert keys_a[i] == u64(prompt_ids[i])
		assert keys_a[i] == keys_b[i]
	}
	for i := 4; i < 8; i++ {
		assert (keys_a[i] & u64(0x8000000000000000)) != 0
		assert (keys_b[i] & u64(0x8000000000000000)) != 0
		assert keys_a[i] != keys_b[i]
	}

	// Insert request A (with image A) into RadixTree.
	mut rt := core.new_radix_tree()
	leaf_a, ins_a := rt.insert_prefix_multimodal(prompt_ids, [span_img_a], [10, 11, 12], 4, 5, 0)
	assert leaf_a > 0 && ins_a == [10, 11, 12]

	// (a) Different image B with identical template + identical grid MUST NOT match past image start (pos 4).
	m_b := rt.match_prefix_multimodal(prompt_ids, [span_img_b], 4)
	assert m_b.matched_tokens == 4, 'expected only pre-image text block (4 toks) to match, got ${m_b.matched_tokens}'
	assert m_b.page_ids == [10]

	// Different image C (even with img_hash=0, differing only in embeds_f16) MUST NOT match past image start.
	m_c := rt.match_prefix_multimodal(prompt_ids, [span_img_c], 4)
	assert m_c.matched_tokens == 4
	assert m_c.page_ids == [10]

	// When image starts at position 0, different image MUST match 0 tokens total.
	span_pos0_a := core.RadixImageSpan{
		start_pos:  0
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0xaaaa)
		embeds_f16: [u16(1), 2, 3, 4]
	}
	span_pos0_b := core.RadixImageSpan{
		start_pos:  0
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0xbbbb)
		embeds_f16: [u16(5), 6, 7, 8]
	}
	mut rt0 := core.new_radix_tree()
	_, _ = rt0.insert_prefix_multimodal(prompt_ids, [span_pos0_a], [20, 21, 22], 4, 3, 0)
	m_pos0_diff := rt0.match_prefix_multimodal(prompt_ids, [span_pos0_b], 4)
	assert m_pos0_diff.matched_tokens == 0

	// (b) Identical image A + identical prompt DOES hit the full prefix cache!
	m_a := rt.match_prefix_multimodal(prompt_ids, [span_img_a], 4)
	assert m_a.matched_tokens == 12
	assert m_a.page_ids == [10, 11, 12]
	assert m_a.gdn_checkpoint_id == 5

	// Server request_runner helper matches the exact same content-keyed tokens.
	srv_span_a := infra.ImageEmbedSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x1111222233334444)
		embeds_f16: [u16(0x3c00), 0x4000, 0x4200, 0x4400]
	}
	srv_span_b := infra.ImageEmbedSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x9999aaaabbbbcccc)
		embeds_f16: [u16(0x3c01), 0x4000, 0x4200, 0x4400]
	}
	req_toks_a := srv_http.build_request_radix_tokens(prompt_ids, [srv_span_a])
	req_toks_b := srv_http.build_request_radix_tokens(prompt_ids, [srv_span_b])
	assert rt.match_prefix_full(req_toks_a, 4).matched_tokens == 12
	assert rt.match_prefix_full(req_toks_b, 4).matched_tokens == 4
	assert prompt_ids == orig_snapshot
}

fn test_host_kv_stream_pool_evict_and_restore_hits() {
	mut pt := core.new_page_table(8, 4, true, false)
	// Configure pinned host RAM pool (2 resident pages, 16 MiB host budget).
	pt.configure_host_kv(8, 16)
	defer {
		pt.close_pools()
	}

	// 1. Append 12 tokens (3 pages of 4 tokens) so page 0..2 populate data and trigger hot-slot spill.
	toks := [u32(10), 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
	pids := pt.append_tokens_kv(42, toks) or { panic('append_tokens_kv failed: ${err}') }
	assert pids.len == 3
	orig_p1_bytes := pt.pages[pids[1]].data.clone()
	assert orig_p1_bytes.len == 16

	// 2. Demote page 1 to RAM -> writes into HostKvStreamPool under (phash, 0).
	phash := pt.demote_to_ram(pids[1]) or { panic('demote_to_ram failed: ${err}') }
	assert phash != 0
	assert pt.host_kv_pool.has_page(phash, 0)
	st_after_put := pt.host_kv_pool_stats()
	assert st_after_put.puts >= 1
	assert st_after_put.used_host_bytes > 0

	// Clear ram_pages map copy to prove restore comes from HostKvStreamPool.get_page()!
	pt.ram_pages.delete(phash)

	// 3. Restore via restore_prefix_from_host -> exercises HostKvStreamPool.get_page() and restores exact bytes!
	restored_pid := pt.restore_prefix_from_host(phash, false) or {
		panic('restore_prefix_from_host failed: ${err}')
	}
	assert pt.pages[restored_pid].data == orig_p1_bytes
	assert pt.pages[restored_pid].tier == .vram
	assert pt.pages[restored_pid].tok_count == 4
	st_after_restore := pt.host_kv_pool_stats()
	assert st_after_restore.hits == 1
	assert st_after_restore.restores == 1
	assert pt.prefix_ram_hits >= 1

	// 4. Direct sequence-page host put -> restore_page_from_host roundtrip.
	seq_bytes := [u8(0xde), 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba, 0xbe, 1, 2, 3, 4, 5, 6, 7, 8]
	pt.host_kv_pool.put_page(u64(777), 3, seq_bytes) or { panic('put_page failed: ${err}') }
	pid_seq := pt.restore_page_from_host(u64(777), 3, false) or {
		panic('restore_page_from_host failed: ${err}')
	}
	assert pt.pages[pid_seq].data == seq_bytes
	assert pt.host_kv_pool_stats().hits == 2
	assert pt.host_kv_pool_stats().restores == 2

	// 5. Missing page increments misses cleanly.
	mut missed := false
	_ = pt.restore_page_from_host(u64(99999), 0, false) or {
		missed = true
		-1
	}
	assert missed
	assert pt.host_kv_pool_stats().misses == 1
}

fn test_disk_tier_admit_after_branch_anchors_and_io_uring_batch_read() {
	tmp_dir := os.join_path(os.temp_dir(), 'disk_tier_uring_admit_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	mut dt := storage.new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
		os.rmdir_all(tmp_dir) or {}
	}

	// Default admit_after = 2 shields NVMe from 1-shot prompts.
	assert dt.stats().admit_after == 2

	p_oneshot := []u8{len: 8192, init: u8((index * 13 + 7) & 0xff)}
	p_shared := []u8{len: 8192, init: u8((index * 17 + 3) & 0xff)}
	p_anchor := []u8{len: 8192, init: u8((index * 23 + 11) & 0xff)}

	// 1-shot prompt: first touch rejected (not persisted).
	admitted_1 := dt.put_page_admitted(u64(0x1001), p_oneshot, false) or {
		panic('put_page_admitted 1 failed: ${err}')
	}
	assert !admitted_1
	assert !dt.has_page(u64(0x1001))

	// Shared prefix: rejected on 1st touch, admitted on 2nd touch!
	admitted_s1 := dt.put_page_admitted(u64(0x2002), p_shared, false) or {
		panic('put_page_admitted s1 failed: ${err}')
	}
	assert !admitted_s1
	assert !dt.has_page(u64(0x2002))
	admitted_s2 := dt.put_page_admitted(u64(0x2002), p_shared, false) or {
		panic('put_page_admitted s2 failed: ${err}')
	}
	assert admitted_s2
	assert dt.has_page(u64(0x2002))

	// Branch-point anchor detection: hit counts drop at index 1 (10->4) and index 3 (4->1).
	anchors := storage.detect_branch_point_anchors([u32(10), 10, 4, 4, 1], 0.25)
	assert anchors == [1, 3]

	// Branch-point anchor admits immediately on 1st touch without waiting for admit_after=2.
	admitted_a := dt.put_page_admitted(u64(0x3003), p_anchor, true) or {
		panic('put_page_admitted anchor failed: ${err}')
	}
	assert admitted_a
	assert dt.has_page(u64(0x3003))
	assert dt.is_branch_anchor(u64(0x3003))

	// Batch read via direct io_uring (with automatic pread_all fallback if kernel/sandbox denies io_uring).
	pages, used_uring := dt.read_pages_batch_uring([u64(0x2002), u64(0x9999), u64(0x3003)], []u64{})
	assert pages.len == 3
	assert pages[0] == p_shared
	assert pages[1].len == 0
	assert pages[2] == p_anchor

	st := dt.stats()
	assert st.admission_rejected == 2
	assert st.admission_admitted == 2
	assert st.branch_anchor_admits == 1
	if used_uring {
		assert st.io_uring_reads == 2
	} else {
		assert st.io_uring_fallbacks == 2
	}
}

fn test_disk_tier_prefix_shadowing_recovers_deeper_disk_and_multimodal_no_collision() {
	tmp_dir := os.join_path(os.temp_dir(), 'disk_tier_prefix_shadow_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	mut dt := storage.new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
		os.rmdir_all(tmp_dir) or {}
	}
	mut pt := core.new_page_table(16, 4, true, false)
	pt.attach_disk_tier(&dt)

	// 16 tokens = 4 blocks of page_size=4.
	prompt := [u32(10), 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 40, 41, 42, 43]
	chashes := core.compute_block_chained_hashes_salted(prompt, 4, 0)
	assert chashes.len == 4

	// Persist all 4 blocks to DiskTier (L3).
	mut payloads := [][]u8{}
	for i := 0; i < 4; i++ {
		p := []u8{len: 256, init: u8((i * 37 + index) & 0xff)}
		payloads << p
		dt.put_page(chashes[i], p) or { panic('dt.put_page ${i} failed: ${err}') }
		assert pt.has_offloaded_prefix_page(chashes[i])
	}
	assert !pt.has_offloaded_prefix_page(0)
	assert !pt.has_offloaded_prefix_page(u64(0xdeadbeefcafebabe))

	// Insert all 4 blocks into RadixTree, then evict the 2 tail blocks from VRAM via evict_lru.
	// Now VRAM only has a shallow 2-block prefix (8 tokens), while DiskTier has all 4 blocks (16 tokens).
	mut rt := core.new_radix_tree()
	rt.insert_prefix(prompt, [1, 2, 3, 4], 4)
	evicted, _ := rt.evict_lru_with_checkpoints(2)
	assert evicted == [4, 3] || evicted == [3, 4]

	// Without tier awareness, VRAM-only match stops at 8 tokens (shallow VRAM shadows DiskTier!).
	m_vram_only := rt.match_prefix_full(prompt, 4)
	assert m_vram_only.matched_tokens == 8
	assert m_vram_only.page_ids == [1, 2]

	// With explicit match_prefix_with_tiers, deeper DiskTier blocks 2 & 3 are recovered (16 tokens)!
	m_tiered := rt.match_prefix_with_tiers(prompt, 4, &pt)
	assert m_tiered.matched_tokens == 16
	assert m_tiered.page_ids == [1, 2, -1, -1]
	assert m_tiered.offloaded_hashes == [u64(0), 0, chashes[2], chashes[3]]

	// With tier_pt attached on RadixTree, match_prefix_full automatically recovers deeper DiskTier depth.
	rt.tier_pt = &pt
	m_auto := rt.match_prefix_full(prompt, 4)
	assert m_auto.matched_tokens == 16
	assert m_auto.page_ids == [1, 2, -1, -1]
	assert m_auto.offloaded_hashes == [u64(0), 0, chashes[2], chashes[3]]

	// Recovered DiskTier hashes load exact original bytes from PageTable/DiskTier.
	restored, _, disk_hits := pt.load_offloaded_prefix_pages_batch(m_auto.offloaded_hashes[2..])
	assert disk_hits == 2
	assert restored.len == 2
	assert restored[0] == payloads[2]
	assert restored[1] == payloads[3]

	// Multimodal content-hash isolation across VRAM + DiskTier:
	// Identical placeholder tokens with DIFFERENT image content hashes NEVER collide on VRAM or DiskTier.
	mm_prompt := [u32(101), 102, 103, 104, 151655, 151655, 151655, 151655, 201, 202, 203, 204]
	span_a := core.RadixImageSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x1111222233334444)
	}
	span_b := core.RadixImageSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x5555666677778888)
	}
	toks_a := core.build_multimodal_radix_tokens(mm_prompt, [span_a])
	ch_a := core.compute_block_chained_hashes_salted(toks_a, 4, 0)
	for i := 0; i < 3; i++ {
		dt.put_page(ch_a[i], []u8{len: 128, init: u8(0xa0 + i)}) or { panic(err) }
	}
	mut rt_mm := core.new_radix_tree()
	rt_mm.tier_pt = &pt
	// Insert only block 0 (shared text prefix) into VRAM; blocks 1..2 live only on DiskTier for image A.
	_, _ = rt_mm.insert_prefix_multimodal(mm_prompt[..4], []core.RadixImageSpan{}, [7], 4, -1, 0)
	// Same image A recovers full 12 tokens across VRAM + DiskTier.
	m_mm_a := rt_mm.match_prefix_multimodal(mm_prompt, [span_a], 4)
	assert m_mm_a.matched_tokens == 12
	assert m_mm_a.page_ids == [7, -1, -1]
	assert m_mm_a.offloaded_hashes == [u64(0), ch_a[1], ch_a[2]]
	// Different image B (identical placeholder tokens!) stops at block 0 (4 tokens) — ZERO collision!
	m_mm_b := rt_mm.match_prefix_multimodal(mm_prompt, [span_b], 4)
	assert m_mm_b.matched_tokens == 4
	assert m_mm_b.page_ids == [7]
	// Pure text with raw placeholder tokens also stops at block 0 (4 tokens) — ZERO collision!
	m_mm_text := rt_mm.match_prefix_full(mm_prompt, 4)
	assert m_mm_text.matched_tokens == 4
	assert m_mm_text.page_ids == [7]
}
