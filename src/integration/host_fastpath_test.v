// Host-side fast-path tests for raw BF16 PLE staging and step loop/tag guards.
//
// Scope & shapes:
//   - Raw BF16 PLE hot-cache staging at c=4/c=8 (64..1536 rows, 32 B/row, < 64 KB).
//   - Single-token O(1) special-token step guards and multi-token fallback flush.
//
// Invariants:
//   - All sub-64 KB staging batches stay inline on the hot-cache path and
//     retain reusable miss scratch buffers on `PleTable`.
//   - Loops inside `<tool_call>` never abort; loops inside `<think>` trigger
//     `loop_detected` and close with `</think>`.
module integration

import cognition.policy
import loader.ple
import tokenizer
import server.http as srv_http

fn build_host_fastpath_tokenizer(with_specials bool) tokenizer.BpeTokenizer {
	b2r, _ := tokenizer.build_byte_unicode()
	mut vocab := map[string]u32{}
	for b_int := 0; b_int < 256; b_int++ {
		r := b2r[u8(b_int)] or { rune(b_int) }
		vocab[r.str()] = u32(b_int)
	}
	mut added := map[string]u32{}
	if with_specials {
		vocab['<tool_call>'] = 300
		vocab['</tool_call>'] = 301
		vocab['<think>'] = 302
		vocab['</think>'] = 303
		added['<tool_call>'] = 300
		added['</tool_call>'] = 301
		added['<think>'] = 302
		added['</think>'] = 303
	}
	return tokenizer.new_bpe_tokenizer(vocab, []string{}, added)
}

fn build_host_fastpath_ple_table(num_rows int, num_heads int, head_dim int) (ple.PleTable, []u16) {
	row_bytes := head_dim * 2
	mut backing := []u16{len: num_rows * head_dim}
	for r := 0; r < num_rows; r++ {
		for d := 0; d < head_dim; d++ {
			backing[r * head_dim + d] = u16(((r * 31 + d * 7 + 13) & 0xffff))
		}
	}
	cap := 256
	sets := cap >> 2 // 64 sets -> 6 bits -> shift = 58
	pt := ple.PleTable{
		metadata_loaded: true
		raw_bf16:        true
		num_heads:       num_heads
		head_dim:        head_dim
		row_bytes:       row_bytes
		rows_per_shard:  i64(num_rows)
		total_rows:      i64(num_rows)
		shards:          [ple.PleShardLoc{
			offset:   0
			num_rows: i64(num_rows)
		}]
		mmap_ptr:        unsafe { voidptr(backing.data) }
		mmap_len:        u64(backing.len * 2)
		bf16_hot_cap:    cap
		bf16_hot_sets:   sets
		bf16_hot_shift:  58
		bf16_hot_tags:   []i64{len: cap, init: i64(-1)}
		bf16_hot_data:   []u8{len: cap * row_bytes}
		bf16_hot_next:   []u8{len: sets}
	}
	return pt, backing
}

fn test_ple_stage_raw_bf16_hot_cache_c4_and_c8_parity() {
	num_heads := 16
	head_dim := 16
	num_rows := 256
	mut pt, backing := build_host_fastpath_ple_table(num_rows, num_heads, head_dim)

	// c=4 decode: 4 * 16 = 64 rows.
	mut rids_c4 := []i64{len: 4 * num_heads}
	for i := 0; i < rids_c4.len; i++ {
		rids_c4[i] = i64(i)
	}
	mut dst_c4 := []u16{len: rids_c4.len * head_dim}
	pt.ple_stage_raw_bf16_range(rids_c4, unsafe { &u16(dst_c4.data) }) or { panic(err) }
	for i := 0; i < rids_c4.len; i++ {
		gid := int(rids_c4[i])
		for d := 0; d < head_dim; d++ {
			assert dst_c4[i * head_dim + d] == backing[gid * head_dim + d]
		}
	}
	hits_before_c4 := pt.hot_hits
	mut dst_c4_hit := []u16{len: rids_c4.len * head_dim}
	pt.ple_stage_raw_bf16_range(rids_c4, unsafe { &u16(dst_c4_hit.data) }) or { panic(err) }
	assert pt.hot_hits == hits_before_c4 + u64(rids_c4.len)
	assert dst_c4_hit == dst_c4

	// c=8 decode: 8 * 16 = 128 rows.
	mut rids_c8 := []i64{len: 8 * num_heads}
	for i := 0; i < rids_c8.len; i++ {
		rids_c8[i] = i64(i)
	}
	mut dst_c8 := []u16{len: rids_c8.len * head_dim}
	pt.ple_stage_raw_bf16_range(rids_c8, unsafe { &u16(dst_c8.data) }) or { panic(err) }
	for i := 0; i < rids_c8.len; i++ {
		gid := int(rids_c8[i])
		for d := 0; d < head_dim; d++ {
			assert dst_c8[i * head_dim + d] == backing[gid * head_dim + d]
		}
	}
	hits_before_c8 := pt.hot_hits
	mut dst_c8_hit := []u16{len: rids_c8.len * head_dim}
	pt.ple_stage_raw_bf16_range(rids_c8, unsafe { &u16(dst_c8_hit.data) }) or { panic(err) }
	assert pt.hot_hits == hits_before_c8 + u64(rids_c8.len)
	assert dst_c8_hit == dst_c8
	// Reusable scratch buffers must be retained on PleTable.
	assert pt.bf16_miss_idxs.cap >= rids_c8.len
	assert pt.bf16_miss_gids.cap >= rids_c8.len
	assert pt.bf16_miss_srcs.cap >= rids_c8.len
}

fn test_ple_stage_raw_bf16_inline_sub_64kb_c4_and_c8_no_threads() {
	// Sub-64 KB batches (512..1536 rows @ 32 B/row) must stay inline on the
	// hot-cache path (incrementing pt.hot_hits) instead of spawning worker threads.
	num_heads := 16
	head_dim := 16 // copy_bytes = 32 B
	num_rows := 2048
	row_bytes := head_dim * 2
	mut backing := []u16{len: num_rows * head_dim}
	for r := 0; r < num_rows; r++ {
		for d := 0; d < head_dim; d++ {
			backing[r * head_dim + d] = u16(((r * 37 + d * 11 + 5) & 0xffff))
		}
	}
	cap := 4096
	sets := cap >> 2 // 1024 sets -> 10 bits -> shift = 54
	mut pt := ple.PleTable{
		metadata_loaded: true
		raw_bf16:        true
		num_heads:       num_heads
		head_dim:        head_dim
		row_bytes:       row_bytes
		rows_per_shard:  i64(num_rows)
		total_rows:      i64(num_rows)
		shards:          [ple.PleShardLoc{
			offset:   0
			num_rows: i64(num_rows)
		}]
		mmap_ptr:        unsafe { voidptr(backing.data) }
		mmap_len:        u64(backing.len * 2)
		bf16_hot_cap:    cap
		bf16_hot_sets:   sets
		bf16_hot_shift:  54
		bf16_hot_tags:   []i64{len: cap, init: i64(-1)}
		bf16_hot_data:   []u8{len: cap * row_bytes}
		bf16_hot_next:   []u8{len: sets}
	}

	for total in [512, 576, 896, 1024, 1536] {
		mut rids := []i64{len: total}
		for i := 0; i < total; i++ {
			rids[i] = i64(i)
		}
		mut dst := []u16{len: total * head_dim}
		pt.ple_stage_raw_bf16_range(rids, unsafe { &u16(dst.data) }) or { panic(err) }
		for i := 0; i < total; i++ {
			for d := 0; d < head_dim; d++ {
				assert dst[i * head_dim + d] == backing[i * head_dim + d]
			}
		}
		hits_before := pt.hot_hits
		mut dst2 := []u16{len: total * head_dim}
		pt.ple_stage_raw_bf16_range(rids, unsafe { &u16(dst2.data) }) or { panic(err) }
		// Inline hot-cache path must have executed (worker path never increments hot_hits).
		assert pt.hot_hits > hits_before
		assert dst2 == dst
	}
	assert pt.bf16_miss_idxs.cap >= 1536
	assert pt.bf16_miss_gids.cap >= 1536
	assert pt.bf16_miss_srcs.cap >= 1536
}

fn test_observe_step_guards_special_tokens_and_loop_guard() {
	tk := build_host_fastpath_tokenizer(true)
	mut st := srv_http.JobForwardState{
		loop_guard: policy.OutputLoopGuard{}
	}
	mut extra := []u32{}

	// Enter <think> via O(1) special token ID 302.
	assert !srv_http.observe_step_guards(mut st, []u32{}, 0, u32(302), f32(0.0), false, &tk, mut extra)
	assert st.guard_toks_resolved
	assert st.guard_toks_single
	assert st.in_think
	assert !st.in_tool_call

	// Enter <tool_call> via O(1) special token ID 300: loop inside tool_call must NOT abort.
	assert !srv_http.observe_step_guards(mut st, []u32{}, 0, u32(300), f32(0.0), false, &tk, mut extra)
	assert st.in_tool_call
	for _ in 0 .. 40 {
		assert !srv_http.observe_step_guards(mut st, []u32{}, 0, u32(`a`), f32(0.0), false, &tk, mut extra)
	}
	assert !st.loop_detected

	// Exit </tool_call> via O(1) special token ID 301.
	assert !srv_http.observe_step_guards(mut st, []u32{}, 0, u32(301), f32(0.0), false, &tk, mut extra)
	assert !st.in_tool_call
	assert st.in_think

	// Repeating token outside tool_call while in_think must trigger loop_detected and emit </think> (303).
	mut triggered := false
	for _ in 0 .. 200 {
		if srv_http.observe_step_guards(mut st, []u32{}, 0, u32(`b`), f32(0.0), false, &tk, mut extra) {
			triggered = true
			break
		}
	}
	assert triggered
	assert st.loop_detected
	assert !st.in_think
	assert extra.len > 0 && extra[extra.len - 1] == u32(303)
}

fn test_observe_step_guards_multitoken_fallback_and_flush() {
	tk := build_host_fastpath_tokenizer(false)
	mut st := srv_http.JobForwardState{
		loop_guard: policy.OutputLoopGuard{}
	}
	mut extra := []u32{}

	// Encode '<tool_call>' as multi-token bytes.
	tc_toks := tk.encode_readonly('<tool_call>')
	assert tc_toks.len > 1
	for tok in tc_toks {
		assert !srv_http.observe_step_guards(mut st, []u32{}, 0, tok, f32(0.0), false, &tk, mut extra)
	}
	assert !st.guard_toks_single
	// Repeating token while inside multi-token <tool_call> must still be suppressed after fallback flush.
	for _ in 0 .. 40 {
		assert !srv_http.observe_step_guards(mut st, []u32{}, 0, u32(`x`), f32(0.0), false, &tk, mut extra)
	}
	assert st.in_tool_call
	assert !st.loop_detected

	// Close '</tool_call>' and flush pending buffer.
	close_toks := tk.encode_readonly('</tool_call>')
	for tok in close_toks {
		assert !srv_http.observe_step_guards(mut st, []u32{}, 0, tok, f32(0.0), false, &tk, mut extra)
	}
	srv_http.flush_step_guards(mut st, &tk)
	assert !st.in_tool_call
	assert st.loop_pending_toks.len == 0
}
