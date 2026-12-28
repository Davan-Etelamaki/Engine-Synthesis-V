module truth

import cognition
import config
import draft
import encoding.binary
import json2
import kv
import loader
import math
import model
import net.http
import os
import scheduler
import server
import storage
import time
import tokenizer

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

pub fn decode_e4m3fn(b u8) f32 {
	sign := if (b & 0x80) != 0 { f32(-1.0) } else { f32(1.0) }
	exp := int((b >> 3) & 0x0f)
	mant := int(b & 0x07)
	if exp == 0 {
		return sign * (f32(mant) / 8.0) * f32(math.pow(2.0, -6))
	}
	if exp == 15 && mant == 7 {
		return f32(math.nan())
	}
	return sign * (f32(1.0) + f32(mant) / 8.0) * f32(math.pow(2.0, exp - 7))
}

pub fn decode_e2m1_nibble(n u8) f32 {
	mags := [f32(0.0), 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
	mag := mags[int(n & 7)]
	return if (n & 8) != 0 { -mag } else { mag }
}

pub fn verify_nvfp4_vector(path string) !ConformanceResult {
	data := os.read_bytes(path)!
	if data.len < 12 || data[0..8].bytestr() != 'ESVECNP4' {
		return error('bad nvfp4 vector header: ${path}')
	}
	count_u32 := binary.little_endian_u32(data[8..12])
	if count_u32 == 0 || count_u32 % 16 != 0 || u64(count_u32) > u64(0x7fffffff) {
		return error('invalid nvfp4 vector count ${count_u32}: ${path}')
	}
	count := int(count_u32)
	packed_off := u64(12)
	scales_off := packed_off + u64(count) / 2
	exp_off := scales_off + u64(count) / 16
	if u64(data.len) < exp_off + u64(count) * 4 {
		return error('truncated nvfp4 vector: ${path}')
	}
	mut max_err := f64(0.0)
	for i := 0; i < count; i++ {
		byte_val := data[int(packed_off) + i / 2]
		nibble := if (i % 2) == 0 { byte_val & 0x0f } else { (byte_val >> 4) & 0x0f }
		sc := decode_e4m3fn(data[int(scales_off) + i / 16])
		got := decode_e2m1_nibble(nibble) * sc
		bits := binary.little_endian_u32(data[int(exp_off) + i * 4..int(exp_off) + i * 4 + 4])
		want := math.f32_from_bits(bits)
		err := math.abs(f64(got) - f64(want))
		if err > max_err {
			max_err = err
		}
	}
	return ConformanceResult{
		vector_name: os.file_name(path)
		passed:      max_err <= 1e-6
		max_abs_err: max_err
		detail:      '${count} elements checked'
	}
}

pub fn verify_page_hash_vector(path string) !ConformanceResult {
	data := os.read_bytes(path)!
	if data.len < 12 || data[0..8].bytestr() != 'ESVECPH1' {
		return error('bad page_hash vector header: ${path}')
	}
	num_cases_u32 := binary.little_endian_u32(data[8..12])
	if u64(num_cases_u32) > u64(0x7fffffff) {
		return error('invalid page_hash case count ${num_cases_u32}: ${path}')
	}
	num_cases := int(num_cases_u32)
	mut off := 12
	for c := 0; c < num_cases; c++ {
		if u64(data.len - off) < 12 {
			return error('truncated page_hash case ${c} header: ${path}')
		}
		prev_h := binary.little_endian_u64(data[off..off + 8])
		off += 8
		ntoks_u32 := binary.little_endian_u32(data[off..off + 4])
		off += 4
		if u64(ntoks_u32) > (u64(data.len - off) / 4) || u64(data.len - off) - u64(ntoks_u32) * 4 < 8 {
			return error('truncated page_hash case ${c} tokens: ${path}')
		}
		ntoks := int(ntoks_u32)
		mut toks := []u32{cap: ntoks}
		for _ in 0 .. ntoks {
			toks << binary.little_endian_u32(data[off..off + 4])
			off += 4
		}
		want := binary.little_endian_u64(data[off..off + 8])
		off += 8
		need_pages := if ntoks > 0 { (ntoks + 255) / 256 + 2 } else { 2 }
		mut pt := kv.new_page_table(need_pages, 256, false, false)
		pt.seq_hashes[1] = prev_h
		if toks.len > 0 {
			pages := pt.append_tokens_kv(1, toks)!
			if pages.len == 0 {
				return error('page_hash vector case ${c}: append_tokens_kv returned 0 pages for ${toks.len} tokens')
			}
		}
		h := pt.seq_hashes[1]
		if h != want {
			return ConformanceResult{
				vector_name: os.file_name(path)
				passed:      false
				max_abs_err: 1.0
				detail:      'case ${c} hash mismatch (got=${h}, want=${want})'
			}
		}
	}
	return ConformanceResult{
		vector_name: os.file_name(path)
		passed:      true
		max_abs_err: 0.0
		detail:      '${num_cases} chained hash cases checked'
	}
}

pub fn verify_store_mmap_vector(path string) !ConformanceResult {
	data := os.read_bytes(path)!
	if data.len < 16 || data[0..8].bytestr() != 'ESVECGS1' {
		return error('bad store_mmap vector header: ${path}')
	}
	cap_u32 := binary.little_endian_u32(data[8..12])
	npairs_u32 := binary.little_endian_u32(data[12..16])
	if u64(cap_u32) > u64(0x7fffffff) || u64(npairs_u32) > u64(data.len - 16) / 12 {
		return error('truncated or invalid store_mmap vector header: ${path}')
	}
	cap := int(cap_u32)
	npairs := int(npairs_u32)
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
				passed:      false
				max_abs_err: 1.0
				detail:      'missing key ${k}'
			}
		}
		if got != want {
			return ConformanceResult{
				vector_name: os.file_name(path)
				passed:      false
				max_abs_err: 1.0
				detail:      'key ${k}: got ${got}, want ${want}'
			}
		}
	}
	return ConformanceResult{
		vector_name: os.file_name(path)
		passed:      true
		max_abs_err: 0.0
		detail:      '${npairs} store ops verified'
	}
}

pub fn verify_tool_parser_conformance() ConformanceResult {
	// 1. Unquoted literal </parameter> in prose value + nested think
	mut p := cognition.StreamParser{}
	payload := '<think>plan</think><tool_call><function=edit_file><parameter=content>hello </parameter> inside value</parameter><parameter=path>/tmp/a.txt</parameter></function></tool_call>'
	mut deltas := p.feed(payload)
	deltas << p.flush()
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
	ok1 := got_reason == 'plan' && got_name == 'edit_file'
		&& got_content == 'hello </parameter> inside value' && got_path == '/tmp/a.txt'

	// 2. Quoted </parameter></tool_call> inside double/single quotes + prose apostrophe + split tags
	mut p2 := cognition.StreamParser{}
	chunks := [
		'<th',
		'ink>step',
		'1</thi',
		'nk>Text <to',
		'ol_call><function=write><parameter=code>s = "</parameter></tool_call>"\n',
		"msg = '</parameter></function>' # don't fail</parameter>",
		'<parameter=ok>yes</parameter></function></tool_call> end',
	]
	mut d2 := []cognition.StreamDelta{}
	for ch in chunks {
		d2 << p2.feed(ch)
	}
	d2 << p2.flush()
	mut r2 := ''
	mut c2 := ''
	mut tc2_name := ''
	mut tc2_code := ''
	mut tc2_ok := ''
	for d in d2 {
		r2 += d.reasoning
		c2 += d.content
		if tc := d.tool_call {
			tc2_name = tc.name
			tc2_code = tc.args['code'] or { '' }
			tc2_ok = tc.args['ok'] or { '' }
		}
	}
	want_code := 's = "</parameter></tool_call>"\nmsg = \'</parameter></function>\' # don\'t fail'
	ok2 := r2 == 'step1' && c2 == 'Text  end' && tc2_name == 'write'
		&& tc2_code == want_code && tc2_ok == 'yes'

	ok := ok1 && ok2
	return ConformanceResult{
		vector_name: 'toolcall_boundary_scan'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'quoted </parameter> + split <think> + apostrophe safe'
	}
}

pub fn verify_bpe_and_template_conformance() ConformanceResult {
	b2r, _ := tokenizer.build_byte_unicode()
	mut vocab := map[string]u32{}
	mut next_id := u32(0)
	for b_int := 0; b_int < 256; b_int++ {
		r := b2r[u8(b_int)] or { rune(b_int) }
		vocab[r.str()] = next_id
		next_id++
	}
	// Add merged subwords matching GPT-2/Qwen byte-level BPE
	merged_tokens := ['he', 'hel', 'hell', 'hello', 'Ġw', 'Ġwo', 'Ġwor', 'Ġworl', 'Ġworld',
		"'t"]
	for mt in merged_tokens {
		vocab[mt] = next_id
		next_id++
	}
	merges := ['h e', 'he l', 'hel l', 'hell o', 'Ġ w', 'Ġw o', 'Ġwo r', 'Ġwor l', 'Ġworl d',
		"' t"]
	added := {
		'<|endoftext|>': u32(1000)
		'<|im_start|>':  u32(1001)
		'<|im_end|>':    u32(1002)
		'<think>':       u32(1003)
		'</think>':      u32(1004)
		'<tool_call>':   u32(1005)
		'</tool_call>':  u32(1006)
	}
	mut tok := tokenizer.new_bpe_tokenizer(vocab, merges, added)

	pre := tokenizer.pretokenize_qwen("hello, world! don't 42")
	pre_ok := pre == ['hello', ',', ' world', '!', ' don', "'t", ' ', '4', '2']

	sample := "<|im_start|>user\nhello world don't 42 café 🚀<|im_end|>\n<|im_start|>assistant\n<think>ok</think><tool_call></tool_call><|im_end|>"
	ids := tok.encode(sample)
	dec := tok.decode(ids)
	// Confirm merged `hello` (259) and `<|im_start|>` (1001) were actually used
	rt_ok := dec == sample && u32(259) in ids && u32(1001) in ids && u32(1005) in ids

	// Qwen4 chat template with tools + historical thinking stripping vs preserve_thinking
	msgs := [
		tokenizer.ChatMessage{
			role:    'system'
			content: 'You are helpful.'
		},
		tokenizer.ChatMessage{
			role:    'user'
			content: 'hi'
		},
		tokenizer.ChatMessage{
			role:              'assistant'
			content:           'done'
			reasoning_content: 'old secret'
		},
		tokenizer.ChatMessage{
			role:    'user'
			content: 'weather?'
		},
		tokenizer.ChatMessage{
			role:              'assistant'
			content:           ''
			reasoning_content: 'check tool'
			tool_calls:        [
				tokenizer.ChatToolCall{
					id:        'call_1'
					name:      'get_weather'
					arguments: '{"city":"Oslo"}'
				},
			]
		},
		tokenizer.ChatMessage{
			role:    'tool'
			content: '{"temp":5}'
		},
	]
	tools := [
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:        'get_weather'
				description: 'Fetch weather'
				parameters:  '{"type":"object"}'
			}
		},
	]
	tpl_no_pres := tokenizer.render_chat_prompt(msgs, tools, true, false, '')
	tpl_pres := tokenizer.render_chat_prompt(msgs, tools, false, true, '')
	tpl_ok := !tpl_no_pres.contains('old secret') && tpl_no_pres.contains('<tools>')
		&& tpl_no_pres.contains('<parameter=city>\nOslo\n</parameter>')
		&& tpl_no_pres.contains('<tool_response>\n{"temp":5}\n</tool_response>')
		&& tpl_pres.contains('old secret') && tpl_pres.ends_with('<|im_start|>assistant\n<think>\n\n</think>\n\n')

	ok := pre_ok && rt_ok && tpl_ok
	return ConformanceResult{
		vector_name: 'bpe_qwen4_template'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'pretok=${pre_ok} roundtrip=${rt_ok} (${ids.len} toks) tpl=${tpl_ok}'
	}
}

pub fn verify_loop_router_conformance() ConformanceResult {
	r := cognition.new_loop_router(1, true)
	d_nothink := r.resolve(false, 0, none)
	d_think := r.resolve(true, 0, none)
	d_ovr2 := r.resolve(false, 2, none)
	d_ovr1 := r.resolve(true, 1, none)
	// Non-looped clamp: default thinking must not bump passes on a model with no
	// recurrent seam; explicit request overrides stay honored.
	nr := cognition.new_loop_router(1, false)
	n_nothink := nr.resolve(true, 0, none)
	n_ovr2 := nr.resolve(false, 2, none)

	mut cd := r.new_cd_state(d_think)
	cont_high_delta := cd.should_continue(0, 0.25, 0.70)
	stop_converged := cd.should_continue(0, 0.005, 0.99)

	sp := cognition.normalize_sampler_params(cognition.SamplerParams{
		temperature:        -0.5
		top_p:              1.5
		min_p:              -0.1
		repetition_penalty: 0.0
		max_tokens:         0
	})
	sp_ok := sp.temperature == 0.0 && sp.top_p == 1.0 && sp.min_p == 0.0
		&& sp.repetition_penalty == 1.0 && sp.max_tokens == 1

	ok := d_nothink.passes == 1 && !d_nothink.use_loop_cd
		&& d_think.passes == 2 && d_think.use_loop_cd
		&& d_ovr2.passes == 2 && d_ovr1.passes == 1
		&& n_nothink.passes == 1 && !n_nothink.use_loop_cd
		&& n_ovr2.passes == 2
		&& cont_high_delta && !stop_converged && cd.early_exited && sp_ok
	return ConformanceResult{
		vector_name: 'loop_router_cd_sampler'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'T1=${d_nothink.passes} T2=${d_think.passes} early_exit=${cd.early_exited} sampler=${sp_ok}'
	}
}

pub fn verify_replay_and_kv_conformance() !ConformanceResult {
	cfg_ramp := draft.ReplayConfig{
		hybrid_tokens: 8
		max_tokens:    256
		gate_rounds:   1
		relax_veto:    true
		batch_cap:     true
		ramp_cap:      true
		anchor_chunk:  false
	}
	cfg_chunk := draft.ReplayConfig{
		hybrid_tokens: 8
		max_tokens:    256
		gate_rounds:   1
		relax_veto:    true
		batch_cap:     true
		ramp_cap:      true
		anchor_chunk:  true
	}
	hist := [u32(10), 20, 30, 40, 50, 60, 70, 80, 90, 100, 10, 20, 30, 40, 50, 60, 70, 80]
	sm := draft.match_suffix(hist, 8, 8)
	mut b := draft.new_replay_bandit(8)
	b.observe(cfg_ramp, 8, 8)
	w := b.target_width(cfg_ramp, sm.matched, 1, 4)
	mut b_chunk := draft.new_replay_bandit(8)
	b_chunk.observe(cfg_chunk, 8, 8)
	w_chunk := b_chunk.target_width(cfg_chunk, sm.matched, 1, 4)
	agrees := b.mtp_agrees(cfg_ramp, [u32(90), 999, 999, 999], sm.draft, sm.matched)

	// GSMMAP01 POSIX file persistence roundtrip
	mmap_path := os.join_path(os.temp_dir(), 'es_conf_gsmmap_${os.getpid()}.bin')
	mut ms1 := draft.open_mmap_file(mmap_path, 64)!
	ms1.insert(0xabc123, 777)
	ms1.close()
	mut ms2 := draft.open_mmap_file(mmap_path, 64)!
	persisted := ms2.lookup(0xabc123) or { u32(0) }
	ms2.close()
	os.rm(mmap_path) or {}

	// XPool + CoW snapshot + extend_cow_tail split
	mut pt := kv.new_page_table(4, 256, true, true)
	p0 := pt.alloc_page(true) or { -1 }
	snap := pt.create_snapshot([p0], 128, 0)
	attached := pt.attach_snapshot(snap)!
	pt.mark_disk_synced(p0)
	reclaimed_busy := pt.reclaim_disk_synced() // ref_count>1 -> must NOT reclaim
	cow_pages := pt.extend_cow_tail([p0], false)!
	cow_split_ok := cow_pages.len == 1 && cow_pages[0] != p0 && pt.pages[p0].ref_count == 2
	pt.release_snapshot(snap)

	// GDN staged begin/commit/discard
	mut gdn := kv.new_gdn_slot_state(0, unsafe { nil }, unsafe { nil })
	gdn.stage_begin()
	gdn.advance_tokens([u32(1), 2, 3, 4])
	gdn.stage_commit(4)
	gdn.stage_begin()
	gdn.stage_discard()
	gdn_ok := gdn.base_seq_pos == 4 && !gdn.staged_active

	// Verify no-MTP scheduler suppresses 1-gram/2-gram GS noise (min_gs_draft_len=3)
	mut gs_cs := config.new_config_store(config.RuntimeConfig{
		min_gs_draft_len: 3
	})
	mut gs_ms := draft.new_mmap_store('', 64)
	gs_ms.insert(draft.ngram_key([u32(11)], 1), 99)
	gs_ms.insert(draft.ngram_key([u32(10), 11], 2), 88)
	mut gs_pt := kv.new_page_table(16, 256, true, true)
	mut gs_sched := scheduler.new_scheduler(gs_cs, &gs_ms, &gs_pt)
	gs_sched.set_forward_fn(fn (inp scheduler.ForwardVerifyInput) !scheduler.ForwardVerifyOutput {
		return scheduler.ForwardVerifyOutput{
			accepted_count: 0
			next_token:     u32(42)
			mtp_tokens:     []u32{}
			finished:       false
		}
	})
	gs_jid := gs_sched.submit_request(scheduler.SubmitReq{
		prompt_tokens:  [u32(10), 11]
		max_new_tokens: 2
	})!
	_ = gs_sched.step_batch()! // prefill
	gs_outs := gs_sched.step_batch()! // decode step 1: must not propose 1/2-gram noise
	mut no_bogus_gs := false
	for o in gs_outs {
		if o.job_id == gs_jid {
			no_bogus_gs = o.proposed_drafts == 0 && o.rewound_toks == 0
				&& o.draft_source == .none
		}
	}

	ok := sm.matched == 8 && sm.draft.len == 8 && sm.draft[0] == 90 && (w == 15 || w == 16) && (w_chunk == 15 || w_chunk == 63 || w_chunk == 64) && agrees
		&& persisted == 777 && attached == [p0] && reclaimed_busy == none && cow_split_ok && gdn_ok
		&& no_bogus_gs && check_telemetry_invariants(8, 32)
	return ConformanceResult{
		vector_name: 'replay_sam_gsmmap_xpool_gdn'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'suffix=${sm.matched} ramp_w=${w} chunk_w=${w_chunk} gsmmap=${persisted == 777} cow=${cow_split_ok} gdn=${gdn_ok} no_gs_noise=${no_bogus_gs}'
	}
}

pub fn verify_suffix_262k_and_disk_tier() !ConformanceResult {
	mut toks := []u32{len: 262144}
	for i := 0; i < 262144; i++ {
		toks[i] = u32((i * 131) % 50000)
	}
	for j := 0; j < 24; j++ {
		toks[262144 - 24 + j] = toks[100000 + j]
	}
	mut si := draft.new_suffix_index(8)
	si.update(toks[..262136])
	t0 := time.sys_mono_now()
	sm := si.match_fast(toks[..262136], 16)
	dt_us := f64(time.sys_mono_now() - t0) / 1000.0

	dt_dir := os.join_path(os.temp_dir(), 'es_disk_tier_conf_${os.getpid()}')
	mut dt := storage.new_disk_tier(dt_dir, 64)
	payload := [u8(1), 2, 3, 4, 5, 6, 7, 8]
	dt.write_page(0x99887766, payload)!
	got := dt.read_page(0x99887766)!
	flushed := dt.flush_on_unload()
	os.rmdir_all(dt_dir) or {}

	mut cs := config.new_config_store(config.RuntimeConfig{
		hybrid_tokens:       8
		replay_anchor_chunk: false
	})
	mut ms := draft.new_mmap_store('', 64)
	mut pt := kv.new_page_table(8, 256, true, true)
	mut sched := scheduler.new_scheduler(cs, &ms, &pt)
	sched.jobs << scheduler.Job{
		id:            1
		prompt_left:   0
		is_generating: true
		tokens:        [u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7, 8]
		bandit:        draft.new_replay_bandit(8)
		suffix_idx:    draft.new_suffix_index(8)
		gdn_state:     kv.new_gdn_slot_state(0, unsafe { nil }, unsafe { nil })
	}
	summary := sched.step([u32(9), 10, 9, 10], 8)
	ok := sm.matched >= 8 && got == payload && flushed == 1 && summary.decode_jobs == 1
		&& summary.graph_bucket in [8, 16, 32]
	return ConformanceResult{
		vector_name: 'suffix262k_disk_sched'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'lookup=${dt_us:.1f}us matched=${sm.matched} bucket=${summary.graph_bucket}'
	}
}

fn mock_infer_fn(prompt_tokens []u32, params cognition.SamplerParams, loop_dec cognition.LoopDecision) server.InferenceResult {
	_ = prompt_tokens
	_ = params
	_ = loop_dec
	return server.InferenceResult{
		chunks:            [
			'<think>ponder',
			'</think>Answer ',
			'<tool_call><function=get_weather><parameter=city>Helsinki</parameter></function></tool_call>',
		]
		completion_tokens: 18
		accepted_draft:    6
		proposed_draft:    8
		gs_hits:           3
		gs_lookups:        4
		gdn_discards:      1
		finish_reason:     'stop'
	}
}

pub fn verify_http_server_conformance() ConformanceResult {
	mut cs := config.new_config_store(config.RuntimeConfig{
		hybrid_tokens:       8
		replay_anchor_chunk: false
	})
	mut pt := kv.new_page_table(16, 256, true, true)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{
		api_key:    'secret-k'
		cache_mode: 'NVFP4'
		infer_fn:   mock_infer_fn
	})
	defer {
		if h.owner != unsafe { nil } {
			h.owner.stop()
		}
	}
	auth_hdr := http.new_header(key: .authorization, value: 'Bearer secret-k')

	// 1. Health open + auth enforcement on /v1/models
	r_health := h.handle(http.Request{ method: .get, url: '/health' })
	r_unauth := h.handle(http.Request{ method: .get, url: '/v1/models' })
	r_models := h.handle(http.Request{ method: .get, url: '/v1/models', header: auth_hdr })
	r_model := h.handle(http.Request{ method: .get, url: '/v1/model', header: auth_hdr })

	// 2. /admin/knobs atomic update + /admin/loop_count epoch bumps
	r_knobs := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth_hdr
		data:   '{"loop_passes":2,"replay_max_tokens":128}'
	})
	r_lc := h.handle(http.Request{ method: .get, url: '/admin/loop_count', header: auth_hdr })
	r_lc_post := h.handle(http.Request{
		method: .post
		url:    '/admin/loop_count'
		header: auth_hdr
		data:   '{"loop_passes":2}'
	})

	// 3. /v1/snapshots lifecycle
	r_snap_post := h.handle(http.Request{
		method: .post
		url:    '/v1/snapshots'
		header: auth_hdr
		data:   '{"page_ids":[0,1],"num_toks":256,"gdn_slot":-1}'
	})
	r_snap_get := h.handle(http.Request{ method: .get, url: '/v1/snapshots', header: auth_hdr })
	r_snap_del := h.handle(http.Request{
		method: .delete
		url:    '/v1/snapshots?snapshot_id=1'
		header: auth_hdr
	})

	// 4. /v1/chat/completions SSE + non-streaming JSON
	chat_req_stream := '{"model":"engine-synthesis","stream":true,"enable_thinking":true,"messages":[{"role":"user","content":"weather?"}]}'
	r_sse := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: auth_hdr
		data:   chat_req_stream
	})
	chat_req_json := '{"model":"engine-synthesis","stream":false,"enable_thinking":true,"messages":[{"role":"user","content":"weather?"}]}'
	r_chat := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: auth_hdr
		data:   chat_req_json
	})

	// 5. /v1/completions + /metrics (Prom & JSON)
	r_cmpl := h.handle(http.Request{
		method: .post
		url:    '/v1/completions'
		header: auth_hdr
		data:   '{"prompt":"hi","stream":false}'
	})
	r_met_prom := h.handle(http.Request{ method: .get, url: '/metrics', header: auth_hdr })
	r_met_json := h.handle(http.Request{ method: .get, url: '/metrics?format=json', header: auth_hdr })

	// 6. Real Scheduler.submit_request + step_batch path via HTTP (no mock infer_fn)
	mut h_sched := server.new_handler(mut cs, mut pt, server.ServerOptions{
		api_key:    'secret-k'
		cache_mode: 'NVFP4'
	})
	defer {
		if h_sched.owner != unsafe { nil } {
			h_sched.owner.stop()
		}
	}
	r_sched_chat := h_sched.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: auth_hdr
		data:   '{"model":"engine-synthesis","stream":false,"messages":[{"role":"user","content":"ping"}]}'
	})

	// 7. Responses, Messages, System One, Decisions, and Admin Reallocate/Benchmark endpoints
	mut json_auth_hdr := http.new_header(key: .authorization, value: 'Bearer secret-k')
	json_auth_hdr.add(.content_type, 'application/json')
	r_resp := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: json_auth_hdr
		data:   '{"model":"engine-synthesis","input":"hello","stream":false}'
	})
	r_resp_toks := h.handle(http.Request{
		method: .post
		url:    '/v1/responses/input_tokens'
		header: json_auth_hdr
		data:   '{"input":"hello world"}'
	})
	r_msg := h.handle(http.Request{
		method: .post
		url:    '/v1/messages'
		header: json_auth_hdr
		data:   '{"model":"engine-synthesis","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}'
	})
	r_s1 := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: json_auth_hdr
		data:   '{"model":"engine-synthesis","state":"test state","questions":{"q":{"type":"noul","instructions":"is this ok?"}}}'
	})
	r_dec := h.handle(http.Request{
		method: .post
		url:    '/v1/decisions'
		header: json_auth_hdr
		data:   '{"model":"engine-synthesis","input":"test state","questions":[{"type":"predicate","name":"ok","instructions":"is this ok?"}]}'
	})
	r_realloc := h.handle(http.Request{
		method: .post
		url:    '/admin/reallocate'
		header: json_auth_hdr
		data:   '{"max_batch_size":4,"max_seq_len":16384,"total_kv_tokens":65536}'
	})
	r_bench := h.handle(http.Request{
		method: .get
		url:    '/admin/benchmark'
		header: auth_hdr
	})

	mut fail_tag := ''
	if !(r_health.status_code == 200) { fail_tag += 'health ' }
	if !(r_unauth.status_code == 401) { fail_tag += 'unauth ' }
	if !(r_models.status_code == 200 && r_models.body.contains('"engine-synthesis"')) {
		fail_tag += 'models '
	}
	if !(r_model.status_code == 200 && r_model.body.contains('"cache_mode":"NVFP4"')) {
		fail_tag += 'model '
	}
	if !(r_knobs.status_code == 200 && r_knobs.body.contains('"epoch":1')) { fail_tag += 'knobs ' }
	if !(r_lc.body.contains('"loop_passes":2') && r_lc_post.body.contains('"epoch":2')) {
		fail_tag += 'lc '
	}
	if !(r_snap_post.status_code == 200 && r_snap_get.body.contains('"active_snapshots":1')) {
		fail_tag += 'snap_get '
	}
	if !(r_snap_del.status_code == 200 && r_snap_del.body.contains('"active_snapshots":0')) {
		fail_tag += 'snap_del '
	}
	if !(r_sse.status_code == 200 && r_sse.body.contains('"reasoning_content":"ponder"') && r_sse.body.contains('"tool_calls"') && r_sse.body.contains('Helsinki') && r_sse.body.contains('data: [DONE]')) {
		fail_tag += 'sse '
	}
	if !(r_chat.status_code == 200 && r_chat.body.contains('"finish_reason":"tool_calls"') && r_chat.body.contains('"accepted_prediction_tokens":6')) {
		fail_tag += 'chat '
	}
	if !(r_cmpl.status_code == 200 && r_cmpl.body.contains('"object":"text_completion"')) {
		fail_tag += 'cmpl '
	}
	if !(r_met_prom.status_code == 200 && r_met_prom.body.contains('es_config_epoch 2')) {
		fail_tag += 'met_prom '
	}
	if !(r_met_json.status_code == 200 && r_met_json.body.contains('"draft_acc_rate":0.7500')) {
		fail_tag += 'met_json '
	}
	if !(r_sched_chat.status_code == 200 && r_sched_chat.body.contains('"prompt_tokens":')) {
		fail_tag += 'sched_chat '
	}
	if !(r_resp.status_code == 200 && r_resp.body.contains('"object":"response"')) {
		fail_tag += 'resp '
	}
	if !(r_resp_toks.status_code == 200 && r_resp_toks.body.contains('"object":"response.input_tokens"')) {
		fail_tag += 'resp_toks '
	}
	if !(r_msg.status_code == 200 && r_msg.body.contains('"type":"message"')) { fail_tag += 'msg ' }
	if !(r_s1.status_code == 200 && r_s1.body.contains('"answers":')) { fail_tag += 's1 ' }
	if !(r_dec.status_code == 200 && r_dec.body.contains('"object":"decision"')) {
		fail_tag += 'dec '
	}
	if !(r_realloc.status_code == 200 && r_realloc.body.contains('"ok":true')) {
		fail_tag += 'realloc '
	}
	if !(r_bench.status_code == 200 && r_bench.body.contains('"radix_prefix_hits":')) {
		fail_tag += 'bench '
	}
	ok := fail_tag.len == 0

	return ConformanceResult{
		vector_name: 'http_sse_knobs_snapshots_metrics'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'fail=[${fail_tag.trim_space()}] auth=${r_unauth.status_code} epoch2=${r_lc_post.body.contains('"epoch":2')} sse=${r_sse.body.contains('data: [DONE]')} metrics=${r_met_json.status_code} resp=${r_resp.status_code} toks=${r_resp_toks.status_code} msg=${r_msg.status_code} s1=${r_s1.status_code} dec=${r_dec.status_code} realloc=${r_realloc.status_code} bench=${r_bench.status_code}'
	}
}

pub fn verify_qwen4_model_scheduler_bridge() !ConformanceResult {
	cfg := config.RuntimeConfig{
		max_batch_size: 6
		// Clamped to the init_device_arenas tail-band audit fallback: the gdn
		// tail band holds 8 MiB @ 64 B/row => max 131072 rows; 16384 keeps this
		// fixture deep inside the band and inside any certified boot ceiling
		// (LE adjudication: ESV_SEQ=65536 flip default, 393216-until-spill).
		// Server-boot tiers live in the launcher, not in conformance fixtures.
		max_seq_len:    16384
		loop_passes:    2
		gdn_staged:     true
		graph_buckets:  [8, 32, 64]
	}
	m := loader.ModelManifest{
		cfg: loader.ModelConfig{
			arch:                  'Qwen4ExpForConditionalGeneration'
			model_type:            'qwen4_exp'
			num_hidden_layers:     48
			num_attention_heads:   16
			num_key_value_heads:   2
			head_dim:              256
			hidden_size:             2560
			moe_intermediate_size:   640
			num_experts:             512
			num_experts_per_tok:     8
			vocab_size:              248320
			max_position_embeddings: 393216
			mtp_num_hidden_layers:   1
		}
	}
	mut qm := model.build_qwen4_exp(cfg, m, 95.6)!
	qm.init_device_arenas(true)!
	defer {
		qm.close()
	}
	res := qm.forward_step(&model.ForwardBatch{
		token_ids:      [u32(101), 102, 103, 104]
		seq_lens:       [i32(64)]
		extra_tokens:   4
		staged_gdn:     true
		loop_passes:    2
		dry_run:        true
		use_cuda_graph: true
	})!
	mtp := qm.forward_mtp_draft(qm.act.hidden, [u32(104)], 4, true)!

	mut cs := config.new_config_store(cfg)
	mut pt := kv.new_page_table(512, cfg.page_size, true, true)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{
		dry_run: true
		model:   &qm
	})
	defer {
		if h.owner != unsafe { nil } {
			h.owner.stop()
		}
	}
	r := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		data:   '{"model":"engine-synthesis","stream":false,"max_tokens":4,"messages":[{"role":"user","content":"ping"}]}'
	})
	ok := res.layers_executed == 96 && res.gdn_steps == 72 && res.qsa_steps == 24
		&& res.moe_steps == 96 && res.gr_mix_steps == 96 && res.graph_bucket == 8
		&& mtp.steps_run == 4 && r.status_code == 200 && r.body.contains('"prompt_tokens":')
	return ConformanceResult{
		vector_name: 'qwen4_model_scheduler_bridge'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'layers=${res.layers_executed} gdn=${res.gdn_steps} qsa=${res.qsa_steps} bucket=${res.graph_bucket} mtp=${mtp.steps_run} http=${r.status_code}'
	}
}

pub fn is_valid_model_dir(dir string) bool {
	if dir.len == 0 || !os.is_dir(dir) {
		return false
	}
	return os.is_file(os.join_path(dir, 'config.json'))
		|| os.is_file(os.join_path(dir, 'params.json'))
}

pub fn verify_qwen4exp_config_and_routing() !ConformanceResult {
	// Optional local model dir override; absent/empty → synthetic fixture below.
	real_dir := os.getenv('ES_QWEN4EXP_MODEL_DIR')
	mut use_fixture := false
	mut target_dir := real_dir
	if !is_valid_model_dir(real_dir) {
		use_fixture = true
		target_dir = os.join_path(os.temp_dir(), 'es_qwen4exp_cfg_conf_${os.getpid()}')
		os.mkdir_all(target_dir)!
		fixture_json := '{"architectures":["Qwen4ExpForConditionalGeneration"],"model_type":"qwen4_exp","text_config":{"full_attention_interval":4,"hc_count":4,"head_dim":256,"heads_per_ngram":8,"hidden_size":2560,"linear_key_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_value_head_dim":128,"max_position_embeddings":393216,"moe_intermediate_size":640,"mtp_num_hidden_layers":1,"ngram_size":3,"num_attention_heads":24,"num_experts":512,"num_experts_per_tok":10,"num_hidden_layers":48,"num_key_value_heads":2,"partial_rotary_factor":0.25,"rope_parameters":{"factor":1.5,"partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"yarn"},"vocab_size":248320}}'
		os.write_file(os.join_path(target_dir, 'config.json'), fixture_json)!
	}
	defer {
		if use_fixture {
			os.rmdir_all(target_dir) or {}
		}
	}

	cfg_file := if os.is_file(os.join_path(target_dir, 'config.json')) {
		os.join_path(target_dir, 'config.json')
	} else {
		os.join_path(target_dir, 'params.json')
	}
	cfg_txt := os.read_file(cfg_file)!
	root := json2.decode[json2.Any](cfg_txt)!.as_map()
	tc := if 'text_config' in root {
		root['text_config'] or { json2.Any(root) }.as_map()
	} else {
		root
	}
	hc_count := (tc['hc_count'] or { json2.Any(0) }).int()
	rope_params := (tc['rope_parameters'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	rope_type := (rope_params['rope_type'] or { json2.Any('') }).str()
	yarn_factor := (rope_params['factor'] or { json2.Any(0.0) }).f32()

	mcfg := loader.load_model_config(target_dir)!
	cfg := config.RuntimeConfig{
		max_batch_size: 6
		// Same tail-band-audit clamp as verify_qwen4_model_scheduler_bridge
		// (16384 rows << 131072 audited cap); fixture must never trip the
		// boot capacity assert — see thread:02db2b31 reconciliation.
		max_seq_len:    16384
		loop_passes:    1
		gdn_staged:     true
		graph_buckets:  [8, 32, 64]
	}
	mut qm := model.build_qwen4_exp(cfg, loader.ModelManifest{ cfg: mcfg }, 95.6)!
	qm.init_device_arenas(true)!
	defer {
		qm.close()
	}

	mut routing_ok := qm.layers.len == 48 && qm.gdn_layers.len == 36 && qm.qsa_layers.len == 12
	for i := 0; i < qm.layers.len; i++ {
		expect_qsa := (i + 1) % 4 == 0
		if expect_qsa {
			if qm.layers[i].kind != .qsa_full_attention || !qm.layers[i].has_qsa
				|| i !in qm.qsa_layers {
				routing_ok = false
			}
		} else {
			if qm.layers[i].kind != .gated_delta_net || qm.layers[i].has_qsa
				|| i !in qm.gdn_layers {
				routing_ok = false
			}
		}
		if !qm.layers[i].has_moe || !qm.layers[i].has_hc_mix {
			routing_ok = false
		}
	}

	res := qm.forward_step(&model.ForwardBatch{
		token_ids:      [u32(101), 102]
		seq_lens:       [i32(16)]
		extra_tokens:   2
		staged_gdn:     true
		loop_passes:    1
		dry_run:        true
		use_cuda_graph: false
	})!

	ok := mcfg.num_hidden_layers == 48 && mcfg.num_experts == 512
		&& mcfg.num_experts_per_tok == 10 && mcfg.rotary_dim == 64 && hc_count == 4
		&& mcfg.hc_count == 4 && (qm.hc_slots.proj_m == 4 || qm.hc_slots.proj_m == 324)
		&& rope_type == 'yarn' && yarn_factor == f32(1.5)
		&& qm.yarn_fac == f32(1.5) && routing_ok && res.layers_executed == 48
		&& res.gdn_steps == 36 && res.qsa_steps == 12 && res.moe_steps == 48
	src_kind := if use_fixture { 'fixture' } else { 'real_config' }
	return ConformanceResult{
		vector_name: 'qwen4exp_config_and_routing'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'src=${src_kind} layers=${qm.layers.len}(gdn=${qm.gdn_layers.len},qsa=${qm.qsa_layers.len}) hc=${mcfg.hc_count} proj_m=${qm.hc_slots.proj_m} experts=${mcfg.num_experts} top_k=${mcfg.num_experts_per_tok} rot=${mcfg.rotary_dim} yarn=${qm.yarn_fac}x'
	}
}

struct PleHashEntry {
	uid  i64
	head int
	idx  int
}

fn ple_ngram_hash_position(tokens []i64, pos int, mult []i64, offs []i64, szs []i64, heads_per_ngram int, eos_token i64) []i64 {
	ngram_size := mult.len
	num_heads := (ngram_size - 1) * heads_per_ngram
	mut prev_eos := -1
	scan_lo := if pos - (ngram_size - 1) > 0 { pos - (ngram_size - 1) } else { 0 }
	for q := pos - 1; q >= scan_lo; q-- {
		if tokens[q] == eos_token {
			prev_eos = q
			break
		}
	}
	seg_start := prev_eos + 1
	mut out := []i64{len: num_heads}
	mut mixed := u64(tokens[pos]) * u64(mult[0])
	for s := 1; s < ngram_size; s++ {
		src := if pos - s >= seg_start && pos - s >= 0 { tokens[pos - s] } else { eos_token }
		mixed ^= u64(src) * u64(mult[s])
		lo := (s - 1) * heads_per_ngram
		for h := lo; h < lo + heads_per_ngram; h++ {
			mut m := i64(mixed) % szs[h]
			if m < 0 {
				m += szs[h]
			}
			out[h] = m + offs[h]
		}
	}
	return out
}

fn ple_ngram_hash_batch(tokens []i64, ctx int, mult []i64, offs []i64, szs []i64, heads_per_ngram int, eos_token i64) ([]i64, []int, []int) {
	num_heads := (mult.len - 1) * heads_per_ngram
	seq_len := tokens.len - ctx
	mut entries := []PleHashEntry{cap: seq_len * num_heads}
	mut prev_eos := -1
	for p := 0; p < tokens.len; p++ {
		if p > 0 && tokens[p - 1] == eos_token {
			prev_eos = p - 1
		}
		if p >= ctx {
			seg_start := prev_eos + 1
			mut mixed := u64(tokens[p]) * u64(mult[0])
			for s := 1; s < mult.len; s++ {
				src := if p - s >= seg_start && p - s >= 0 { tokens[p - s] } else { eos_token }
				mixed ^= u64(src) * u64(mult[s])
				lo := (s - 1) * heads_per_ngram
				for h := lo; h < lo + heads_per_ngram; h++ {
					mut m := i64(mixed) % szs[h]
					if m < 0 {
						m += szs[h]
					}
					idx := (p - ctx) * num_heads + h
					entries << PleHashEntry{
						uid:  m + offs[h]
						head: h
						idx:  idx
					}
				}
			}
		}
	}
	entries.sort_with_compare(fn (a &PleHashEntry, b &PleHashEntry) int {
		if a.uid < b.uid {
			return -1
		}
		if a.uid > b.uid {
			return 1
		}
		if a.idx < b.idx {
			return -1
		}
		if a.idx > b.idx {
			return 1
		}
		return 0
	})
	mut uids := []i64{}
	mut heads := []int{}
	mut inverse := []int{len: seq_len * num_heads}
	mut last := i64(-1)
	for e in entries {
		if uids.len == 0 || e.uid != last {
			last = e.uid
			uids << last
			heads << e.head
		}
		inverse[e.idx] = uids.len - 1
	}
	return uids, inverse, heads
}

pub fn verify_ple_ngram_hash_conformance() !ConformanceResult {
	ngram_size := 3
	heads_per_ngram := 8
	num_heads := (ngram_size - 1) * heads_per_ngram
	eos := i64(248044)
	mult := [i64(0x27d4eb2f165667c5), i64(0x165667b19e3779f9), i64(0x3243f6a8885a308d)]
	szs := [i64(17), 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79]
	mut offs := []i64{len: num_heads}
	mut running_off := i64(0)
	for h := 0; h < num_heads; h++ {
		offs[h] = running_off
		running_off += szs[h]
	}

	// 1. Disjoint per-head offset range invariant
	mut disjoint_ok := true
	for h := 1; h < num_heads; h++ {
		if offs[h - 1] + szs[h - 1] > offs[h] {
			disjoint_ok = false
		}
	}

	// 2. EOS boundary isolation: tokens before EOS must not affect hashes after EOS
	h_eos_a := ple_ngram_hash_position([i64(99), eos, 30, 40], 3, mult, offs, szs, heads_per_ngram, eos)
	h_eos_b := ple_ngram_hash_position([i64(10), eos, 30, 40], 3, mult, offs, szs, heads_per_ngram, eos)
	h_no_eos := ple_ngram_hash_position([i64(10), 20, 30, 40], 3, mult, offs, szs, heads_per_ngram, eos)
	h_bos_a := ple_ngram_hash_position([i64(30), 40], 1, mult, offs, szs, heads_per_ngram, eos)
	h_bos_b := ple_ngram_hash_position([eos, 30, 40], 2, mult, offs, szs, heads_per_ngram, eos)

	mut range_ok := true
	mut ascending_ok := true
	for h := 0; h < num_heads; h++ {
		if h_eos_a[h] < offs[h] || h_eos_a[h] >= offs[h] + szs[h] {
			range_ok = false
		}
		if h > 0 && h_eos_a[h] <= h_eos_a[h - 1] {
			ascending_ok = false
		}
	}
	eos_isolated := h_eos_a == h_eos_b && h_bos_a == h_bos_b && h_eos_a == h_bos_a
	mut bigram_same := true
	mut trigram_diff := false
	for h := 0; h < heads_per_ngram; h++ {
		if h_eos_a[h] != h_no_eos[h] {
			bigram_same = false
		}
	}
	for h := heads_per_ngram; h < num_heads; h++ {
		if h_eos_a[h] != h_no_eos[h] {
			trigram_diff = true
		}
	}

	// 3. Batch dedup + inverse reconstruction across repeated 3-gram separated by EOS
	seq := [i64(10), 20, 30, eos, 10, 20, 30]
	uids, inv, heads := ple_ngram_hash_batch(seq, 0, mult, offs, szs, heads_per_ngram, eos)
	mut dedup_ok := uids.len > 0 && uids.len < seq.len * num_heads && inv.len == seq.len * num_heads
	for h := 0; h < num_heads; h++ {
		idx_first := 2 * num_heads + h
		idx_second := 6 * num_heads + h
		if inv[idx_first] != inv[idx_second] || heads[inv[idx_first]] != h {
			dedup_ok = false
		}
	}

	// 4. Deterministic PleTable binary row lookup using computed 3-gram UIDs
	row_bytes := 16
	ple_tmp := os.join_path(os.temp_dir(), 'es_ple_ngram_conf_${os.getpid()}.bin')
	mut table_bytes := []u8{len: int(running_off) * row_bytes}
	for uid_i := 0; uid_i < int(running_off); uid_i++ {
		base := uid_i * row_bytes
		binary.little_endian_put_u64(mut table_bytes[base..base + 8], u64(uid_i) ^ 0x504c45334752414d)
		binary.little_endian_put_u64(mut table_bytes[base + 8..base + 16], u64(uid_i * 7 + 3))
	}
	os.write_file_array(ple_tmp, table_bytes)!
	mut ple := loader.new_ple_table(ple_tmp, 0, 64, false)
	defer {
		ple.close()
		os.rm(ple_tmp) or {}
	}
	mut ple_lookup_ok := true
	for h := 0; h < num_heads; h++ {
		uid := h_no_eos[h]
		row := ple.fetch_token_row(u32(uid), row_bytes)!
		got_tag := binary.little_endian_u64(row[0..8])
		want_tag := u64(uid) ^ 0x504c45334752414d
		if got_tag != want_tag {
			ple_lookup_ok = false
			break
		}
	}

	ok := disjoint_ok && range_ok && ascending_ok && eos_isolated && bigram_same && trigram_diff
		&& dedup_ok && ple_lookup_ok
	return ConformanceResult{
		vector_name: 'ple_3gram_eos_hash'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'heads=${num_heads} total_rows=${running_off} uids=${uids.len}/${seq.len * num_heads} eos=${eos_isolated} ple_pread=${ple_lookup_ok}'
	}
}

pub fn run_all_conformance(dir string) ![]ConformanceResult {
	mut results := []ConformanceResult{}
	results << verify_nvfp4_vector(os.join_path(dir, 'nvfp4_quant_dequant.bin'))!
	results << verify_page_hash_vector(os.join_path(dir, 'page_hash.bin'))!
	results << verify_store_mmap_vector(os.join_path(dir, 'store_mmap.bin'))!
	results << verify_tool_parser_conformance()
	results << verify_bpe_and_template_conformance()
	results << verify_loop_router_conformance()
	results << verify_replay_and_kv_conformance()!
	results << verify_suffix_262k_and_disk_tier()!
	results << verify_http_server_conformance()
	results << verify_qwen4_model_scheduler_bridge()!
	results << verify_qwen4exp_config_and_routing()!
	results << verify_ple_ngram_hash_conformance()!
	results << verify_admin_surface_conformance()
	results << verify_calibrated_eval_conformance()
	results << verify_eval_reliability_conformance()
	results << verify_long_context_recall_conformance()
	return results
}

pub fn check_telemetry_invariants(acc_a u64, acc_w u64) bool {
	return acc_w == 0 || acc_a <= acc_w
}

pub fn default_kld_corpus_text() string {
	return 'Paged attention partitions key-value caches into fixed-size physical blocks so that dynamic sequences share prefixes without contiguous memory fragmentation. When multiple concurrent requests share a common system prompt, a radix prefix tree pins the shared pages in VRAM and replays recurrent state checkpoints without re-prefilling earlier tokens.\n\nIn speculative decoding, a lightweight draft proposer predicts candidate continuations that the target model verifies in a single forward pass. Acceptance rates depend on both token entropy and the alignment between draft and target distributions; computing exact FP64 Kullback-Leibler divergence across the full vocabulary measures quantization fidelity far more reliably than single-token perplexity alone.\n\nModern memory hierarchies balance HBM capacity against pinned host RAM and NVMe storage. By streaming cold pages to host slabs and verifying every disk segment with cryptographic checksums and exact token identifiers, an inference engine can recover warm prefixes across restarts while guaranteeing bit-exact cache integrity.'
}

pub struct KldDetailedReport {
pub:
	tokens       int
	nll          f64
	ppl          f64
	ref_ppl      f64
	delta_ppl    f64
	top1_match   f64
	top5_match   f64
	kld_mean     f64
	kld_median   f64
	kld_p95      f64
	kld_max      f64
	kld_sym_mean f64
}

pub const kld_detailed_max_samples = 65536

pub struct KldDetailedAccumulator {
pub mut:
	base         KldAccumulator
	ref_nll_sum  f64
	ref_nll_comp f64
	ref_tokens   int
	max_samples  int = kld_detailed_max_samples
	kld_samples  []f64
}

pub fn (mut acc KldDetailedAccumulator) observe_logits_f32(logits []f32, target_token u32, ref_logprobs []f64) {
	if logits.len == 0 {
		return
	}
	prev_kld_n := acc.base.kld_tokens
	acc.base.observe_logits_f32(logits, target_token, ref_logprobs)
	if acc.base.kld_tokens > prev_kld_n {
		// Record direct per-token KL sample (avoids sum subtraction cancellation).
		cap_s := if acc.max_samples > 0 && acc.max_samples <= kld_detailed_max_samples {
			acc.max_samples
		} else {
			kld_detailed_max_samples
		}
		if acc.kld_samples.len >= cap_s {
			drop := acc.kld_samples.len - cap_s + 1
			acc.kld_samples = acc.kld_samples[drop..].clone()
		}
		acc.kld_samples << acc.base.last_kld_fwd
	}
	tid := int(target_token)
	if ref_logprobs.len == logits.len && tid >= 0 && tid < ref_logprobs.len {
		acc.ref_nll_sum, acc.ref_nll_comp = neumaier_add(acc.ref_nll_sum, acc.ref_nll_comp, -ref_logprobs[tid])
		acc.ref_tokens++
	}
}

pub fn (acc &KldDetailedAccumulator) finalize() KldDetailedReport {
	base := acc.base.finalize()
	mut median := 0.0
	mut p95 := 0.0
	mut kmax := 0.0
	if acc.kld_samples.len > 0 {
		mut sorted := acc.kld_samples.clone()
		sorted.sort()
		n := sorted.len
		median = if (n % 2) == 1 {
			sorted[n / 2]
		} else {
			0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
		}
		p95_idx := int(math.floor(0.95 * f64(n - 1)))
		p95 = sorted[p95_idx]
		kmax = sorted[n - 1]
	}
	ref_ppl := if acc.ref_tokens > 0 {
		math.exp((acc.ref_nll_sum + acc.ref_nll_comp) / f64(acc.ref_tokens))
	} else {
		0.0
	}
	delta_ppl := if acc.ref_tokens > 0 { base.ppl - ref_ppl } else { 0.0 }
	return KldDetailedReport{
		tokens:       base.tokens
		nll:          base.nll
		ppl:          base.ppl
		ref_ppl:      ref_ppl
		delta_ppl:    delta_ppl
		top1_match:   base.top1_match
		top5_match:   base.top5_match
		kld_mean:     base.kld_forward
		kld_median:   median
		kld_p95:      p95
		kld_max:      kmax
		kld_sym_mean: base.kld_sym
	}
}

const kld_ref_magic = 'ESKLD001'

pub fn write_kld_ref_bin(path string, eval_ids []u32, vocab_size int, logprobs_rows [][]f64) ! {
	mut buf := []u8{cap: 20 + eval_ids.len * 4 + logprobs_rows.len * vocab_size * 4}
	buf << kld_ref_magic.bytes()
	mut tmp4 := []u8{len: 4}
	binary.little_endian_put_u32(mut tmp4, u32(eval_ids.len))
	buf << tmp4
	binary.little_endian_put_u32(mut tmp4, u32(vocab_size))
	buf << tmp4
	binary.little_endian_put_u32(mut tmp4, u32(logprobs_rows.len))
	buf << tmp4
	for tid in eval_ids {
		binary.little_endian_put_u32(mut tmp4, tid)
		buf << tmp4
	}
	for row in logprobs_rows {
		for i := 0; i < vocab_size; i++ {
			v := if i < row.len { f32(row[i]) } else { f32(-1e30) }
			binary.little_endian_put_u32(mut tmp4, math.f32_bits(v))
			buf << tmp4
		}
	}
	os.write_file_array(path, buf)!
}

pub fn read_kld_ref_bin(path string) !([]u32, int, [][]f64) {
	data := os.read_bytes(path)!
	if data.len < 20 || data[0..8].bytestr() != kld_ref_magic {
		return error('invalid KLD reference file header: ${path}')
	}
	n_ids_u32 := binary.little_endian_u32(data[8..12])
	vocab_u32 := binary.little_endian_u32(data[12..16])
	n_rows_u32 := binary.little_endian_u32(data[16..20])
	mut pos := 20
	if vocab_u32 == 0 || u64(n_ids_u32) > u64(0x7fffffff) || u64(vocab_u32) > u64(0x7fffffff)
		|| u64(n_rows_u32) > u64(0x7fffffff)
		|| u64(n_ids_u32) > u64(data.len - pos) / 4 {
		return error('truncated or invalid KLD reference header: ${path}')
	}
	n_ids := int(n_ids_u32)
	vocab_size := int(vocab_u32)
	n_rows := int(n_rows_u32)
	mut eval_ids := []u32{cap: n_ids}
	for _ in 0 .. n_ids {
		eval_ids << binary.little_endian_u32(data[pos..pos + 4])
		pos += 4
	}
	rem_floats := u64(data.len - pos) / 4
	if u64(n_rows) > rem_floats / u64(vocab_size) {
		return error('truncated KLD reference rows: ${path}')
	}
	mut rows := [][]f64{cap: n_rows}
	for _ in 0 .. n_rows {
		mut row := []f64{len: vocab_size}
		for i := 0; i < vocab_size; i++ {
			bits := binary.little_endian_u32(data[pos..pos + 4])
			row[i] = f64(math.f32_from_bits(bits))
			pos += 4
		}
		rows << row
	}
	return eval_ids, vocab_size, rows
}
