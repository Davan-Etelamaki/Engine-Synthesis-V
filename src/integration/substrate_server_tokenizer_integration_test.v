// Scope: Substrate server/tokenizer integration tests (draft prefix, ws_prefill, MCP, parallel BPE, generation_config).
// Targets: server.stable_draft_prefix, server.handle_ws_prefill_message, handle_mcp, tokenizer parallel parity, load_generation_config.
// Invariants: bit-for-bit parity between parallel and serial BPE and valid generation config parsing.
module integration

import config
import kv.core
import math
import net.http
import os
import server.http as shttp
import server.protocols.openai
import strings
import tokenizer

fn test_stable_draft_prefix_and_ws_prefill_and_mcp() {
	// stable_draft_prefix holds back partial trailing word
	assert openai.stable_draft_prefix('') == ''
	assert openai.stable_draft_prefix('partial') == ''
	assert openai.stable_draft_prefix('hello wor') == 'hello '
	assert openai.stable_draft_prefix('hello world ') == 'hello world '
	assert openai.stable_draft_prefix('line1\nline2') == 'line1\n'
	assert openai.stable_draft_prefix('foo(bar') == 'foo('

	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := core.new_page_table(16, 256, true, true)
	mut h := shttp.new_handler(mut cs, mut pt, shttp.ServerOptions{})

	// ws_prefill message handler
	ws_res := openai.handle_ws_prefill_message(mut h.openai_st, '{"text":"hello world par","cached_prefix_tokens":0}')
	assert ws_res.contains('"stable_len":12')
	assert ws_res.contains('"tokens":')
	assert ws_res.contains('"cached_prefix_tokens":')

	// MCP initialize
	r_init := h.handle_mcp(http.Request{
		method: .post
		url:    '/mcp'
		data:   '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}'
	})
	assert r_init.status_code == 200
	assert r_init.body.contains('"engine-synthesis-v"')
	assert r_init.body.contains('"tools"')

	// MCP tools/list
	r_list := h.handle_mcp(http.Request{
		method: .post
		url:    '/mcp'
		data:   '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}'
	})
	assert r_list.status_code == 200
	for tool in ['esv_status', 'esv_telemetry', 'esv_knobs_get', 'esv_knobs_set', 'esv_benchmark',
		'esv_prewarm'] {
		assert r_list.body.contains('"${tool}"')
	}

	// MCP tools/call: esv_status, esv_telemetry, esv_knobs_get, esv_knobs_set, esv_benchmark, esv_prewarm
	for tool in ['esv_status', 'esv_telemetry', 'esv_knobs_get', 'esv_benchmark'] {
		rc := h.handle_mcp(http.Request{
			method: .post
			url:    '/mcp'
			data:   '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"${tool}","arguments":{}}}'
		})
		assert rc.status_code == 200
		assert rc.body.contains('"isError":false')
	}
	r_set := h.handle_mcp(http.Request{
		method: .post
		url:    '/mcp'
		data:   '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"esv_knobs_set","arguments":{"knobs":{"chunk_size":512}}}}'
	})
	assert r_set.status_code == 200
	assert r_set.body.contains('"isError":false')
	assert cs.snapshot().chunk_size == 512

	r_pre := h.handle_mcp(http.Request{
		method: .post
		url:    '/mcp'
		data:   '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"esv_prewarm","arguments":{"prompt":"hello world"}}}'
	})
	assert r_pre.status_code == 200
	assert r_pre.body.contains('"isError":false')
}

fn test_parallel_bpe_matches_serial_bit_for_bit() {
	b2r, _ := tokenizer.build_byte_unicode()
	mut vocab := map[string]u32{}
	mut next_id := u32(0)
	for b := 0; b < 256; b++ {
		r := b2r[u8(b)] or { rune(b) }
		vocab[r.str()] = next_id
		next_id++
	}
	g := b2r[u8(` `)] or { rune(` `) }
	for tok_s in ['th', 'the', '${g.str()}the', 'in', 'ing', 'er', 're', 'on', 'an', 'ed'] {
		vocab[tok_s] = next_id
		next_id++
	}
	merges := ['t h', 'th e', '${g.str()} the', 'i n', 'in g', 'e r', 'r e', 'o n', 'a n', 'e d']
	mut tok := tokenizer.new_bpe_tokenizer(vocab, merges, map[string]u32{})

	mut sb := strings.new_builder(12000)
	for i := 0; i < 200; i++ {
		sb.write_string("The engine's parallel tokenizer splits line ${i} cleanly on spaces, punctuation! Running 12345 tests.\n")
	}
	big_text := sb.str()
	assert big_text.len >= 4096

	serial_ids := tok.encode_plain_serial(big_text)
	par_ro_ids := tok.encode_readonly(big_text)
	par_mut_ids := tok.encode(big_text)
	assert par_ro_ids == serial_ids
	assert par_mut_ids == serial_ids
	assert tok.decode(par_ro_ids) == big_text
}

fn test_load_generation_config() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_gen_cfg_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	// Missing file returns sentinel defaults
	def_missing := tokenizer.load_generation_config(tmp_dir)
	assert def_missing.temperature < 0.0
	assert def_missing.top_p < 0.0
	assert def_missing.top_k == -1
	assert def_missing.eos_token_ids.len == 0

	// Array eos_token_id + sampling defaults
	cfg_path := os.join_path(tmp_dir, 'generation_config.json')
	os.write_file(cfg_path, '{"temperature":0.7,"top_p":0.9,"top_k":40,"repetition_penalty":1.05,"eos_token_id":[151645,151643]}') or {
		panic(err)
	}
	cfg := tokenizer.load_generation_config(tmp_dir)
	assert math.abs(f64(cfg.temperature) - 0.7) < 1e-4
	assert math.abs(f64(cfg.top_p) - 0.9) < 1e-4
	assert cfg.top_k == 40
	assert math.abs(f64(cfg.repetition_penalty) - 1.05) < 1e-4
	assert cfg.eos_token_ids == [u32(151645), u32(151643)]

	// Scalar eos_token_id
	os.write_file(cfg_path, '{"temperature":0.0,"eos_token_id":151645}') or { panic(err) }
	cfg2 := tokenizer.load_generation_config(tmp_dir)
	assert cfg2.temperature == 0.0
	assert cfg2.eos_token_ids == [u32(151645)]
}
