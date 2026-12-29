// Scope: Unit tests for SGF compaction turn offloading and mixed-precision KV policy construction.
// Targets: offload_compacted_turns_to_sgf, new_mixed_precision_kv_policy.
// Invariants: empty/whitespace turns write 0 entries; valid turns persist via SGF controller; out-of-range layer overrides ignored; num_layers >= 1.
// Roofline: O(turns) SGF writes and O(overrides) map construction.
module codecs

import os
import storage
import time

fn test_offload_compacted_turns_to_sgf_roundtrip() {
	tmp := os.join_path(os.temp_dir(), 'esv_sgf_compact_${time.sys_mono_now()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	store := storage.new_native_memory_store(tmp) or { panic(err) }
	mut ctrl := new_sgf_orbital_controller(SgfConfig{}, store)

	// Empty dropped_turns must return 0.
	assert offload_compacted_turns_to_sgf(mut ctrl, 'conv-empty', []CompactionTurn{}, 0) == 0

	// Whitespace-only turns are skipped and return 0.
	blank := [
		CompactionTurn{ role: 'user', content: '   \n\t  ', tokens: 2 },
	]
	assert offload_compacted_turns_to_sgf(mut ctrl, 'conv-blank', blank, 10) == 0

	// Real turns with empty conv_id default to 'default' and persist statements.
	turns := [
		CompactionTurn{ role: 'user', content: 'Server host is alpha-01. Port is 9000.', tokens: 12 },
		CompactionTurn{ role: 'assistant', content: 'Confirmed alpha-01 listens on 9000.', tokens: 10 },
	]
	written := offload_compacted_turns_to_sgf(mut ctrl, '', turns, 4)
	assert written > 0
}

fn test_new_mixed_precision_kv_policy_bounds() {
	p := new_mixed_precision_kv_policy(8, .nvfp4, [-1, 0, 3, 7, 8, 99])
	assert p.num_layers == 8
	assert p.default_codec == .nvfp4
	assert p.layer_overrides.len == 3
	assert p.layer_overrides[0] or { KvCodec.nvfp4 } == .full_kv_bf16
	assert p.layer_overrides[3] or { KvCodec.nvfp4 } == .full_kv_bf16
	assert p.layer_overrides[7] or { KvCodec.nvfp4 } == .full_kv_bf16
	assert (-1) !in p.layer_overrides
	assert 8 !in p.layer_overrides
	assert 99 !in p.layer_overrides

	// Non-positive num_layers clamps to 1 and only accepts layer 0.
	p_min := new_mixed_precision_kv_policy(0, .kvarn, [0, 1])
	assert p_min.num_layers == 1
	assert p_min.default_codec == .kvarn
	assert p_min.layer_overrides.len == 0
}

fn test_parse_kv_codec_strict_aliases_and_errors() {
	assert (parse_kv_codec_strict('  NVFP4 ') or { panic(err) }) == .nvfp4
	assert (parse_kv_codec_strict('fp4') or { panic(err) }) == .nvfp4
	assert (parse_kv_codec_strict('e4m3fn') or { panic(err) }) == .fp8_e4m3
	assert (parse_kv_codec_strict('int8') or { panic(err) }) == .k8v8
	assert (parse_kv_codec_strict('k8v4') or { panic(err) }) == .k8v4
	assert (parse_kv_codec_strict('k4v4') or { panic(err) }) == .k4v4
	assert (parse_kv_codec_strict('kvlinc') or { panic(err) }) == .k4v4_kvlinc
	assert (parse_kv_codec_strict('tq4') or { panic(err) }) == .turbo4
	assert (parse_kv_codec_strict('f16') or { panic(err) }) == .fp16
	assert (parse_kv_codec_strict('k4v2') or { panic(err) }) == .kvarn
	assert (parse_kv_codec_strict('dlsa') or { panic(err) }) == .d_lsa
	assert (parse_kv_codec_strict('whtq4') or { panic(err) }) == .wht_q4_0
	assert (parse_kv_codec_strict('polar') or { panic(err) }) == .polar_quant
	assert (parse_kv_codec_strict('bf16') or { panic(err) }) == .full_kv_bf16
	assert (parse_kv_codec_strict('aqua') or { panic(err) }) == .aqua_kv
	if _ := parse_kv_codec_strict('bogus_codec') {
		assert false, 'expected error for unknown KV codec'
	}
	if _ := parse_kv_codec_strict('   ') {
		assert false, 'expected error for blank KV codec'
	}
	assert splitmix64(0) != splitmix64(1)
}
