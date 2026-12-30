module openai

import config
import contracts
import encoding.base64
import json2
import math
import net.http
import server.infra
import server.wire
import strings
import tokenizer

const eg2_max_batch_items = 256

pub fn get_eg2_engine(mut ctx OpenAiProtocolState, model_dir string) !contracts.EmbeddingEnginePort {
	ctx.eg2_mu.@lock()
	defer {
		ctx.eg2_mu.unlock()
	}
	if ctx.eg2_model_path == model_dir {
		if eg2 := ctx.eg2_engine {
			return eg2
		}
	}
	if ctx.load_eg2_fn == unsafe { nil } {
		return error('embedding engine loader not configured')
	}
	cfg := ctx.cfg_store.snapshot()
	pooling := if cfg.pooling_mode == 'last' { 'last' } else { 'mean' }
	eng := ctx.load_eg2_fn(model_dir, pooling)!
	ctx.eg2_engine = eng
	ctx.eg2_model_path = model_dir
	return eng
}

pub fn decode_token_id_array(mut ctx OpenAiProtocolState, arr []json2.Any) ?string {
	mut ids := []u32{cap: arr.len}
	for elem in arr {
		match elem {
			int {
				if elem < 0 {
					return none
				}
				ids << u32(elem)
			}
			i64 {
				if elem < 0 {
					return none
				}
				ids << u32(elem)
			}
			f64 {
				if elem < 0 || math.floor(elem) != elem {
					return none
				}
				ids << u32(elem)
			}
			else {
				return none
			}
		}
	}
	if tk := ctx.tok {
		return tk.decode(ids)
	}
	ctx.eg2_mu.@lock()
	eg2_opt := ctx.eg2_engine
	ctx.eg2_mu.unlock()
	if eg2 := eg2_opt {
		return eg2.decode_token_ids(ids)
	}
	mut bytes := []u8{cap: ids.len}
	for id in ids {
		if id > 0 && id <= 256 {
			bytes << u8(id - 1)
		}
	}
	return bytes.bytestr()
}

pub fn encode_embedding_f32_base64(vec []f32) string {
	mut raw := []u8{len: vec.len * 4}
	for i, f in vec {
		bits := math.f32_bits(infra.sanitize_f32(f))
		off := i * 4
		raw[off] = u8(bits & 0xff)
		raw[off + 1] = u8((bits >> 8) & 0xff)
		raw[off + 2] = u8((bits >> 16) & 0xff)
		raw[off + 3] = u8((bits >> 24) & 0xff)
	}
	return base64.encode(raw)
}

pub fn handle_embeddings(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'POST required on /v1/embeddings', 'method_not_allowed')
	}
	req_map := wire.decode_json_object(req.data) or {
		return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut inputs := []string{}
	if inp_any := req_map['input'] {
		match inp_any {
			string {
				inputs << inp_any
			}
			[]json2.Any {
				if inp_any.len > 0 {
					if decoded_single := decode_token_id_array(mut ctx, inp_any) {
						inputs << decoded_single
					} else {
						for item in inp_any {
							if inputs.len >= eg2_max_batch_items {
								return wire.err_resp(.bad_request, 'input exceeds maximum batch size of ${eg2_max_batch_items}', 'invalid_request_error')
							}
							match item {
								string {
									inputs << item
								}
								[]json2.Any {
									if dec := decode_token_id_array(mut ctx, item) {
										inputs << dec
									} else {
										return wire.err_resp(.bad_request, 'Invalid token ID array in input', 'invalid_request_error')
									}
								}
								else {
									inputs << item.str()
								}
							}
						}
					}
				}
			}
			else {
				inputs << inp_any.str()
			}
		}
	}
	if inputs.len == 0 {
		return wire.err_resp(.bad_request, 'input must be a non-empty string, array of strings, or token ID array', 'invalid_request_error')
	}
	dims := if d := req_map['dimensions'] { d.int() } else { 768 }
	if dims <= 0 || dims !in contracts.eg2_mrl_dims {
		return wire.err_resp(.bad_request, 'Invalid dimensions ${dims}; supported dimensions are 128, 256, 512, 768', 'invalid_dimension')
	}
	mut task_name := 'document'
	if task_any := req_map['task'] {
		match task_any {
			string {
				task_name = task_any
			}
			else {
				return wire.err_resp(.bad_request, "task must be 'query' or 'document'", 'invalid_task')
			}
		}
	} else if input_type_any := req_map['input_type'] {
		match input_type_any {
			string {
				task_name = input_type_any
			}
			else {
				return wire.err_resp(.bad_request, "input_type must be 'query' or 'document'", 'invalid_task')
			}
		}
	}
	if task_name !in ['query', 'document'] {
		return wire.err_resp(.bad_request, "Unsupported task '${task_name}'; expected 'query' or 'document'", 'invalid_task')
	}
	mut encoding_format := 'float'
	if ef_any := req_map['encoding_format'] {
		if !(ef_any is json2.Null) {
			encoding_format = ef_any.str().trim_space().to_lower()
		}
	}
	if encoding_format !in ['float', 'base64', 'multivector_f16'] {
		return wire.err_resp(.bad_request, "Unsupported encoding_format '${encoding_format}'; expected 'float', 'base64', or 'multivector_f16'", 'invalid_request_error')
	}
	pooling_mode := if p_any := req_map['pooling'] {
		p_any.str().trim_space().to_lower()
	} else {
		''
	}
	if pooling_mode == 'splade' {
		sl_any := req_map['splade_logits'] or {
			return wire.err_resp(.bad_request, 'splade_logits required when pooling=splade', 'invalid_request_error')
		}
		seq_len_s := (req_map['seq_len'] or { json2.Any(0) }).int()
		vocab_size_s := (req_map['vocab_size'] or { json2.Any(0) }).int()
		sl_arr := sl_any.as_array()
		mut sl_f32 := []f32{cap: sl_arr.len}
		for item in sl_arr {
			sl_f32 << f32(item.f64())
		}
		if ctx.cognition_ops.pool_splade_max_then_log1p == unsafe { nil } {
			return wire.err_resp(.service_unavailable, 'cognition_ops.pool_splade_max_then_log1p callback is not wired', 'callback_unwired')
		}
		sparse := ctx.cognition_ops.pool_splade_max_then_log1p(sl_f32, seq_len_s, vocab_size_s) or {
			return wire.err_resp(.bad_request, 'Invalid SPLADE input: ${err}', 'invalid_request_error')
		}
		verify_ref := (req_map['verify_ref'] or { json2.Any(false) }).bool()
		if verify_ref {
			if ctx.cognition_ops.pool_splade_log1p_then_max_ref == unsafe { nil } {
				return wire.err_resp(.service_unavailable, 'cognition_ops.pool_splade_log1p_then_max_ref callback is not wired', 'callback_unwired')
			}
			ref_sparse := ctx.cognition_ops.pool_splade_log1p_then_max_ref(sl_f32, seq_len_s, vocab_size_s) or {
				return wire.err_resp(.internal_server_error, 'SPLADE reference check failed: ${err}', 'server_error')
			}
			if ref_sparse.len != sparse.len {
				return wire.err_resp(.internal_server_error, 'SPLADE ref parity len mismatch: fast=${sparse.len} ref=${ref_sparse.len}', 'server_error')
			}
			for i, sw in sparse {
				rw := ref_sparse[i]
				if sw.token_id != rw.token_id || math.f32_bits(sw.weight) != math.f32_bits(rw.weight) {
					return wire.err_resp(.internal_server_error, 'SPLADE ref parity mismatch at index ${i}', 'server_error')
				}
			}
		}
		mut sb_s := strings.new_builder(256)
		sb_s.write_string('{"object":"list","pooling":"splade"')
		if verify_ref {
			sb_s.write_string(',"ref_parity":true')
		}
		sb_s.write_string(',"data":[{"object":"sparse_embedding","index":0,"indices":[')
		for i, sw in sparse {
			if i > 0 {
				sb_s.write_u8(`,`)
			}
			sb_s.write_string('${sw.token_id}')
		}
		sb_s.write_string('],"values":[')
		for i, sw in sparse {
			if i > 0 {
				sb_s.write_u8(`,`)
			}
			sb_s.write_string('${infra.sanitize_f32(sw.weight):.6f}')
		}
		sb_s.write_string(']}]}')
		return wire.json_resp(.ok, sb_s.str())
	}
	query_tmpl := (req_map['query_template'] or { json2.Any('') }).str()
	doc_tmpl := (req_map['doc_template'] or { json2.Any('') }).str()
	instruction := (req_map['instruction'] or { json2.Any('') }).str()
	collapse_ws := (req_map['collapse_whitespace'] or { json2.Any(false) }).bool()
	if query_tmpl.len > 0 || doc_tmpl.len > 0 || collapse_ws {
		if ctx.cognition_ops.apply_text_prep == unsafe { nil } {
			return wire.err_resp(.service_unavailable, 'cognition_ops.apply_text_prep callback is not wired', 'callback_unwired')
		}
		prep_cfg := contracts.TextPrepConfig{
			query_template:      query_tmpl
			doc_template:        doc_tmpl
			trim_whitespace:     true
			collapse_whitespace: collapse_ws
		}
		mut prepped := []string{cap: inputs.len}
		for inp in inputs {
			p := ctx.cognition_ops.apply_text_prep(prep_cfg, task_name == 'query', inp, instruction) or {
				return wire.err_resp(.bad_request, 'Invalid text prep template: ${err}', 'invalid_request_error')
			}
			prepped << p
		}
		inputs = prepped.clone()
	}
	cfg := ctx.cfg_store.snapshot()
	eg2 := get_eg2_engine(mut ctx, cfg.model_dir) or {
		return wire.err_resp(.bad_request, 'EmbeddingGemma-2 model not available at ${cfg.model_dir}: ${err}', 'unsupported_model')
	}
	task := if task_name == 'query' {
		contracts.Eg2EncodeTask.query
	} else {
		contracts.Eg2EncodeTask.document
	}
	vecs := eg2.encode_embeddings_task(inputs, dims, task) or {
		err_msg := '${err}'
		if err_msg.contains('dimension') {
			return wire.err_resp(.bad_request, 'Invalid dimensions: ${err_msg}', 'invalid_dimension')
		}
		return wire.err_resp(.internal_server_error, 'Embedding generation failed: ${err_msg}', 'embedding_failed')
	}
	mut prompt_toks := 0
	for inp in inputs {
		prompt_toks += ctx.encode_prompt(inp).len
	}
	mut sb := strings.new_builder(4096)
	sb.write_string('{"object":"list","data":[')
	if encoding_format == 'multivector_f16' {
		if ctx.pack_f16_multivector_fn == unsafe { nil } {
			return wire.err_resp(.service_unavailable, 'pack_f16_multivector_fn callback is not wired', 'callback_unwired')
		}
		mv_buf, mv_descs, unpacked_lens := ctx.pack_f16_multivector_fn(vecs) or {
			return wire.err_resp(.internal_server_error, 'multivector_f16 pack failed: ${err}', 'embedding_failed')
		}
		for i, desc in mv_descs {
			if i > 0 {
				sb.write_string(',')
			}
			if desc.byte_offset < 0 || desc.byte_len < 0 || desc.byte_offset > mv_buf.len
				|| desc.byte_len > mv_buf.len - desc.byte_offset {
				return wire.err_resp(.internal_server_error, 'multivector_f16 slice out of bounds', 'embedding_failed')
			}
			slice_b64 := base64.encode(mv_buf[desc.byte_offset..desc.byte_offset + desc.byte_len])
			token_dims := if i < unpacked_lens.len { unpacked_lens[i] } else { 0 }
			sb.write_string('{"object":"embedding","index":${i},"encoding_format":"multivector_f16","num_tokens":${desc.num_tokens},"token_dims":${token_dims},"embedding":${wire.jstr(slice_b64)}}')
		}
	} else {
		for i, v in vecs {
			if i > 0 {
				sb.write_string(',')
			}
			if encoding_format == 'base64' {
				sb.write_string('{"object":"embedding","index":${i},"embedding":${wire.jstr(encode_embedding_f32_base64(v))}}')
			} else {
				sb.write_string('{"object":"embedding","index":${i},"embedding":[')
				for j, f in v {
					if j > 0 {
						sb.write_string(',')
					}
					cf := infra.sanitize_f32(f)
					sb.write_string('${cf:.6f}')
				}
				sb.write_string(']}')
			}
		}
	}
	sb.write_string('],"model":${wire.jstr(cfg.served_name)},"usage":{"prompt_tokens":${prompt_toks},"total_tokens":${prompt_toks}}}')
	return wire.json_resp(.ok, sb.str())
}

// ===== Unified Multi-Task Reranking POST /v1/rerank =====

pub struct RerankResult {
pub:
	index           int
	relevance_score f64
}

pub fn cosine_similarity(a []f32, b []f32) f64 {
	n := if a.len < b.len { a.len } else { b.len }
	if n == 0 {
		return 0.0
	}
	mut dot := 0.0
	mut na := 0.0
	mut nb := 0.0
	for i := 0; i < n; i++ {
		av := f64(a[i])
		bv := f64(b[i])
		dot += av * bv
		na += av * av
		nb += bv * bv
	}
	denom := math.sqrt(na) * math.sqrt(nb)
	if denom <= 0.0 || math.is_nan(denom) || math.is_inf(denom, 0) {
		return 0.0
	}
	return infra.sanitize_f64(dot / denom)
}

pub fn format_rerank_results_json(results []RerankResult, docs []string, doc_titles []string, limit int, return_documents bool) string {
	mut sb := strings.new_builder(512)
	sb.write_string('{"results":[')
	for i := 0; i < limit; i++ {
		if i > 0 {
			sb.write_string(',')
		}
		r := results[i]
		doc_part := if return_documents && r.index >= 0 && r.index < docs.len {
			title_part := if r.index < doc_titles.len && doc_titles[r.index].len > 0 {
				',"title":${wire.jstr(doc_titles[r.index])}'
			} else {
				''
			}
			',"document":{"text":${wire.jstr(docs[r.index])}${title_part}}'
		} else {
			''
		}
		sb.write_string('{"index":${r.index},"relevance_score":${infra.sanitize_f64(r.relevance_score):.6f}${doc_part}}')
	}
	sb.write_string(']}')
	return sb.str()
}

pub fn handle_rerank(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'POST required on /v1/rerank', 'method_not_allowed')
	}
	req_map := wire.decode_json_object(req.data) or {
		return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	query := (req_map['query'] or { json2.Any('') }).str()
	if query.len == 0 {
		return wire.err_resp(.bad_request, 'query must be a non-empty string', 'invalid_request_error')
	}
	mut docs := []string{}
	mut doc_titles := []string{}
	if docs_any := req_map['documents'] {
		match docs_any {
			[]json2.Any {
				if docs_any.len > eg2_max_batch_items {
					return wire.err_resp(.bad_request, 'documents exceeds maximum batch size of ${eg2_max_batch_items}', 'invalid_request_error')
				}
				for item in docs_any {
					match item {
						string {
							docs << item
							doc_titles << ''
						}
						map[string]json2.Any {
							docs << (item['text'] or { json2.Any('') }).str()
							doc_titles << (item['title'] or { json2.Any('') }).str()
						}
						else {
							docs << item.str()
							doc_titles << ''
						}
					}
				}
			}
			else {}
		}
	}
	if docs.len == 0 {
		return wire.err_resp(.bad_request, 'documents must be a non-empty array', 'invalid_request_error')
	}
	top_n := if tn := req_map['top_n'] { tn.int() } else { 0 }
	return_documents := if rd := req_map['return_documents'] {
		!(rd is json2.Null) && rd.bool()
	} else {
		false
	}
	dims := if d := req_map['dimensions'] { d.int() } else { 768 }
	if dims <= 0 || dims !in contracts.eg2_mrl_dims {
		return wire.err_resp(.bad_request, 'Invalid dimensions ${dims}; supported dimensions are 128, 256, 512, 768', 'invalid_dimension')
	}
	cfg := ctx.cfg_store.snapshot()
	eg2 := get_eg2_engine(mut ctx, cfg.model_dir) or {
		return wire.err_resp(.bad_request, 'EmbeddingGemma-2 model not available at ${cfg.model_dir}: ${err}', 'unsupported_model')
	}
	q_vecs := eg2.encode_queries([query], dims) or {
		return wire.err_resp(.internal_server_error, 'Rerank query encoding failed: ${err}', 'rerank_failed')
	}
	doc_vecs := eg2.encode_documents(doc_titles, docs, dims) or {
		return wire.err_resp(.internal_server_error, 'Rerank document encoding failed: ${err}', 'rerank_failed')
	}
	if q_vecs.len != 1 || doc_vecs.len != docs.len {
		return wire.err_resp(.internal_server_error, 'Rerank encoding returned mismatched vector count', 'rerank_failed')
	}
	q_vec := q_vecs[0]
	mut results := []RerankResult{cap: docs.len}
	for i := 0; i < docs.len; i++ {
		results << RerankResult{
			index:           i
			relevance_score: infra.sanitize_f64(cosine_similarity(q_vec, doc_vecs[i]))
		}
	}
	results.sort(a.relevance_score > b.relevance_score)
	limit := if top_n > 0 && top_n < results.len { top_n } else { results.len }
	return wire.json_resp(.ok, format_rerank_results_json(results, docs, doc_titles, limit, return_documents))
}

// ===== Parity Endpoints: /tokenize, /detokenize, /apply-template, /props, /v1/status =====

pub fn handle_tokenize(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'POST required on /tokenize', 'method_not_allowed')
	}
	req_map := wire.decode_json_object(req.data) or {
		return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	text := (req_map['text'] or {
		req_map['prompt'] or { req_map['content'] or { json2.Any('') } }
	}).str()
	ids := if text.len > 0 { ctx.encode_prompt(text) } else { []u32{} }
	mut sb := strings.new_builder(ids.len * 6 + 32)
	sb.write_string('{"tokens":[')
	for i, id in ids {
		if i > 0 {
			sb.write_string(',')
		}
		sb.write_string('${id}')
	}
	sb.write_string('],"length":${ids.len}}')
	return wire.json_resp(.ok, sb.str())
}

pub fn handle_detokenize(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'POST required on /detokenize', 'method_not_allowed')
	}
	req_map := wire.decode_json_object(req.data) or {
		return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut ids := []u32{}
	if toks_any := req_map['tokens'] {
		toks_arr := toks_any.as_array()
		if toks_arr.len > eg2_max_batch_items {
			return wire.err_resp(.bad_request, 'tokens exceeds maximum length of ${eg2_max_batch_items}', 'invalid_request_error')
		}
		for item in toks_arr {
			iv := item.int()
			if iv >= 0 {
				ids << u32(iv)
			}
		}
	}
	mut decoded := ''
	if ctx.vocab_strs.len > 0 {
		mut inc := tokenizer.new_incremental_word_detokenizer(ctx.vocab_strs, false)
		mut streamed := strings.new_builder(ids.len * 4 + 8)
		for tid in ids {
			streamed.write_string(inc.step_token(tid))
		}
		inc.reset()
		reference := inc.decode_sequence_reference(ids)
		if streamed.str() != reference {
			return wire.err_resp(.internal_server_error, 'incremental detokenizer diverged from reference', 'detokenize_parity_mismatch')
		}
		decoded = reference
	} else if tok := ctx.tok {
		decoded = tok.decode(ids)
	}
	return wire.json_resp(.ok, '{"text":${wire.jstr(decoded)}}')
}

pub fn handle_apply_template(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'POST required on /apply-template', 'method_not_allowed')
	}
	req_map := wire.decode_json_object(req.data) or {
		return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	msgs := infra.parse_messages(req_map)
	tools := infra.parse_tools(req_map)
	mut enable_think := (req_map['enable_thinking'] or { json2.Any(true) }).bool()
	if ctk := req_map['chat_template_kwargs'] {
		ctk_map := ctk.as_map()
		if et := ctk_map['enable_thinking'] {
			enable_think = et.bool()
		}
	}
	preserve_think := (req_map['preserve_thinking'] or { json2.Any(true) }).bool()
	custom_tpl := (req_map['chat_template'] or { json2.Any('') }).str()
	want_spans := (req_map['return_generation_spans'] or { json2.Any(false) }).bool()
	if want_spans && custom_tpl.len > 0 {
		if ctx.render_chat_template_with_spans_fn == unsafe { nil } {
			return wire.err_resp(.service_unavailable, 'render_chat_template_with_spans_fn callback is not wired', 'callback_unwired')
		}
		jres := ctx.render_chat_template_with_spans_fn(custom_tpl, msgs, enable_think, !enable_think,
			tools) or {
			return wire.err_resp(.bad_request, 'Invalid chat_template: ${err}', 'invalid_request_error')
		}
		mut sp_sb := strings.new_builder(64)
		sp_sb.write_u8(`[`)
		for si, sp in jres.generation_spans {
			if si > 0 {
				sp_sb.write_u8(`,`)
			}
			if sp.len >= 2 {
				sp_sb.write_string('[${sp[0]},${sp[1]}]')
			} else {
				sp_sb.write_string('[]')
			}
		}
		sp_sb.write_u8(`]`)
		return wire.json_resp(.ok, '{"prompt":${wire.jstr(jres.text)},"generation_spans":${sp_sb.str()}}')
	}
	rendered := tokenizer.render_chat_prompt(msgs, tools, enable_think, preserve_think, custom_tpl)
	return wire.json_resp(.ok, '{"prompt":${wire.jstr(rendered)}}')
}

pub fn handle_props_status(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	if req.method != .get {
		return wire.err_resp(.method_not_allowed, 'GET required', 'method_not_allowed')
	}
	cfg := ctx.cfg_store.snapshot()
	tel := ctx.get_telemetry_snapshot()
	sched_m := tel.sched_m
	total_pages := tel.total_pages
	used_pages := tel.used_pages
	free_pages := if total_pages >= used_pages { total_pages - used_pages } else { 0 }
	disk_bytes := tel.disk_bytes
	m_snap := ctx.metrics_snapshot()
	http_active := m_snap.active_jobs
	req_tot := m_snap.requests_total
	owner_mode_s := if ctx.owner_mode_str.len > 0 { ctx.owner_mode_str } else { 'off' }
	eff_kv := config.total_context_tokens(cfg)
	return wire.json_resp(.ok, '{"status":"ok","served_name":${wire.jstr(cfg.served_name)},"model":${wire.jstr(cfg.served_name)},"epoch":${cfg.epoch},"draft_mode":${wire.jstr(cfg.draft_mode)},"cache_mode":${wire.jstr(ctx.opts.cache_mode)},"sched_owner":${wire.jstr(owner_mode_s)},"sm_count":${tel.sm_count},"max_seq_len":${cfg.max_seq_len},"max_batch_size":${cfg.max_batch_size},"total_kv_tokens":${eff_kv},"page_size":${tel.page_size},"chunk_size":${cfg.chunk_size},"active_jobs":${sched_m.active_jobs},"http_active_jobs":${http_active},"prefill_jobs":${sched_m.prefill_jobs},"decode_jobs":${sched_m.decode_jobs},"requests_total":${req_tot},"kv_pages_total":${total_pages},"kv_pages_used":${used_pages},"kv_pages_free":${free_pages},"kv_vram_bytes":${tel.kv_vram_bytes},"radix_index_bytes":${tel.radix_index_bytes},"evicted_pages":${tel.evicted_pages},"dropped_tokens":${tel.dropped_tokens},"xpool_evictions":${tel.xpool_evictions},"disk_encrypted":${tel.disk_encrypted},"radix_cached_pages":${sched_m.radix_cached_pages},"prefix_ram_pages":${sched_m.prefix_ram_pages},"prefix_disk_pages":${sched_m.prefix_disk_pages},"prefix_ram_hits":${sched_m.prefix_ram_hits},"prefix_disk_hits":${sched_m.prefix_disk_hits},"disk_tier_bytes":${disk_bytes},"sysmem_kv_mb":${cfg.sysmem_kv_mb},"sysmem_recurrent_mb":${cfg.sysmem_recurrent_mb},"disk_cache_mb":${cfg.disk_cache_mb}}')
}
