module truth

import cognition
import config
import draft
import encoding.binary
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
				passed:      false
				max_abs_err: 1.0
				detail:      'case ${c} hash mismatch'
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
	r := cognition.new_loop_router(1, false)
	d_nothink := r.resolve(false, 0, none)
	d_think := r.resolve(true, 0, none)
	d_ovr2 := r.resolve(false, 2, none)
	d_ovr1 := r.resolve(true, 1, none)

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
		&& cont_high_delta && !stop_converged && cd.early_exited && sp_ok
	return ConformanceResult{
		vector_name: 'loop_router_cd_sampler'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'T1=${d_nothink.passes} T2=${d_think.passes} early_exit=${cd.early_exited} sampler=${sp_ok}'
	}
}

pub fn verify_replay_and_kv_conformance() !ConformanceResult {
	cfg := draft.ReplayConfig{
		hybrid_tokens: 8
		max_tokens:    256
		gate_rounds:   1
		relax_veto:    true
		batch_cap:     true
		ramp_cap:      true
	}
	hist := [u32(10), 20, 30, 40, 50, 60, 70, 80, 90, 100, 10, 20, 30, 40, 50, 60, 70, 80]
	sm := draft.match_suffix(hist, 8, 8)
	mut b := draft.new_replay_bandit(8)
	b.observe(cfg, 8, 8)
	w := b.target_width(cfg, sm.matched, 1, 4)
	agrees := b.mtp_agrees(cfg, [u32(90), 999, 999, 999], sm.draft, sm.matched)

	// GSMMAP01 POSIX file persistence roundtrip
	mmap_path := os.join_path(os.temp_dir(), 'es_conf_gsmmap.bin')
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
	gdn.stage_commit(4)
	gdn.stage_begin()
	gdn.stage_discard()
	gdn_ok := gdn.base_seq_pos == 4 && !gdn.staged_active

	ok := sm.matched == 8 && sm.draft.len == 8 && sm.draft[0] == 90 && w == 32 && agrees
		&& persisted == 777 && attached == [p0] && reclaimed_busy == none && cow_split_ok && gdn_ok
		&& check_telemetry_invariants(8, 32)
	return ConformanceResult{
		vector_name: 'replay_sam_gsmmap_xpool_gdn'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'suffix=${sm.matched} ramp_w=${w} gsmmap=${persisted == 777} cow=${cow_split_ok} gdn=${gdn_ok}'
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

	dt_dir := os.join_path(os.temp_dir(), 'es_disk_tier_conf')
	mut dt := storage.new_disk_tier(dt_dir, 64)
	payload := [u8(1), 2, 3, 4, 5, 6, 7, 8]
	dt.write_page(0x99887766, payload)!
	got := dt.read_page(0x99887766)!
	flushed := dt.flush_on_unload()
	os.rmdir_all(dt_dir) or {}

	mut cs := config.new_config_store(config.RuntimeConfig{})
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
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv.new_page_table(16, 256, true, true)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{
		api_key:    'secret-k'
		cache_mode: 'NVFP4'
		infer_fn:   mock_infer_fn
	})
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
		data:   '{"page_ids":[0,1],"num_toks":256,"gdn_slot":0}'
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
	r_sched_chat := h_sched.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: auth_hdr
		data:   '{"model":"engine-synthesis","stream":false,"messages":[{"role":"user","content":"ping"}]}'
	})

	ok := r_health.status_code == 200 && r_unauth.status_code == 401
		&& r_models.status_code == 200 && r_models.body.contains('"engine-synthesis"')
		&& r_model.status_code == 200 && r_model.body.contains('"cache_mode":"NVFP4"')
		&& r_knobs.status_code == 200 && r_knobs.body.contains('"epoch":1')
		&& r_lc.body.contains('"loop_passes":2') && r_lc_post.body.contains('"epoch":2')
		&& r_snap_post.status_code == 200 && r_snap_get.body.contains('"active_snapshots":1')
		&& r_snap_del.status_code == 200 && r_snap_del.body.contains('"active_snapshots":0')
		&& r_sse.status_code == 200 && r_sse.body.contains('"reasoning_content":"ponder"')
		&& r_sse.body.contains('"tool_calls"') && r_sse.body.contains('Helsinki')
		&& r_sse.body.contains('data: [DONE]')
		&& r_chat.status_code == 200 && r_chat.body.contains('"finish_reason":"tool_calls"')
		&& r_chat.body.contains('"accepted_prediction_tokens":6')
		&& r_cmpl.status_code == 200 && r_cmpl.body.contains('"object":"text_completion"')
		&& r_met_prom.status_code == 200 && r_met_prom.body.contains('es_config_epoch 2')
		&& r_met_json.status_code == 200 && r_met_json.body.contains('"draft_acc_rate":0.7500')
		&& r_sched_chat.status_code == 200 && r_sched_chat.body.contains('"prompt_tokens":')

	return ConformanceResult{
		vector_name: 'http_sse_knobs_snapshots_metrics'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'auth=${r_unauth.status_code} epoch2=${r_lc_post.body.contains('"epoch":2')} sse=${r_sse.body.contains('data: [DONE]')} metrics=${r_met_json.status_code}'
	}
}

pub fn verify_qwen4_model_scheduler_bridge() !ConformanceResult {
	cfg := config.RuntimeConfig{
		max_batch_size: 6
		max_seq_len:    393216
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
			hidden_size:           2560
			num_experts:           512
			num_experts_per_tok:   8
			vocab_size:            248320
			mtp_num_hidden_layers: 1
		}
	}
	mut qm := model.build_qwen4_exp(cfg, m, 95.6)!
	qm.init_device_arenas(true)!
	defer {
		qm.close()
	}
	res := qm.forward_step(model.ForwardBatch{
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
	return results
}

pub fn check_telemetry_invariants(acc_a u64, acc_w u64) bool {
	return acc_w == 0 || acc_a <= acc_w
}
