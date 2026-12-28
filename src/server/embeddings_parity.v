module server

import cognition
import config
import encoding.base64
import json2
import math
import model
import net.http
import strings
import tokenizer

fn (mut h Handler) get_eg2_engine(model_dir string) !&model.EmbeddingGemma2Engine {
	h.eg2_mu.@lock()
	defer {
		h.eg2_mu.unlock()
	}
	if h.eg2_model_path == model_dir && h.eg2_engine != unsafe { nil } {
		return h.eg2_engine
	}
	eng := model.load_embedding_gemma2(model_dir)!
	cfg := h.cfg_store.snapshot()
	eng_ptr := &model.EmbeddingGemma2Engine{
		...eng
		pooling_mode: if cfg.pooling_mode == 'last' { 'last' } else { 'mean' }
	}
	h.eg2_engine = eng_ptr
	h.eg2_model_path = model_dir
	return eng_ptr
}

fn (mut h Handler) decode_token_id_array(arr []json2.Any) ?string {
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
	if tk := h.tok {
		return tk.decode(ids)
	}
	h.eg2_mu.@lock()
	eg2 := h.eg2_engine
	h.eg2_mu.unlock()
	if eg2 != unsafe { nil } {
		return eg2.tok.decode(ids)
	}
	mut bytes := []u8{cap: ids.len}
	for id in ids {
		if id > 0 && id <= 256 {
			bytes << u8(id - 1)
		}
	}
	return bytes.bytestr()
}

fn encode_embedding_f32_base64(vec []f32) string {
	mut raw := []u8{len: vec.len * 4}
	for i, f in vec {
		bits := math.f32_bits(sanitize_f32(f))
		off := i * 4
		raw[off] = u8(bits & 0xff)
		raw[off + 1] = u8((bits >> 8) & 0xff)
		raw[off + 2] = u8((bits >> 16) & 0xff)
		raw[off + 3] = u8((bits >> 24) & 0xff)
	}
	return base64.encode(raw)
}

fn (mut h Handler) handle_embeddings(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/embeddings', 'method_not_allowed')
	}
	req_map := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut inputs := []string{}
	if inp_any := req_map['input'] {
		match inp_any {
			string {
				inputs << inp_any
			}
			[]json2.Any {
				if inp_any.len > 0 {
					if decoded_single := h.decode_token_id_array(inp_any) {
						inputs << decoded_single
					} else {
						for item in inp_any {
							match item {
								string {
									inputs << item
								}
								[]json2.Any {
									if dec := h.decode_token_id_array(item) {
										inputs << dec
									} else {
										return err_resp(.bad_request, 'Invalid token ID array in input', 'invalid_request_error')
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
		return err_resp(.bad_request, 'input must be a non-empty string, array of strings, or token ID array', 'invalid_request_error')
	}
	dims := if d := req_map['dimensions'] { d.int() } else { 768 }
	if dims <= 0 || dims !in model.eg2_mrl_dims {
		return err_resp(.bad_request, 'Invalid dimensions ${dims}; supported dimensions are 128, 256, 512, 768', 'invalid_dimension')
	}
	mut task_name := 'document'
	if task_any := req_map['task'] {
		match task_any {
			string {
				task_name = task_any
			}
			else {
				return err_resp(.bad_request, "task must be 'query' or 'document'", 'invalid_task')
			}
		}
	} else if input_type_any := req_map['input_type'] {
		match input_type_any {
			string {
				task_name = input_type_any
			}
			else {
				return err_resp(.bad_request, "input_type must be 'query' or 'document'", 'invalid_task')
			}
		}
	}
	if task_name !in ['query', 'document'] {
		return err_resp(.bad_request, "Unsupported task '${task_name}'; expected 'query' or 'document'", 'invalid_task')
	}
	mut encoding_format := 'float'
	if ef_any := req_map['encoding_format'] {
		if !(ef_any is json2.Null) {
			encoding_format = ef_any.str().trim_space().to_lower()
		}
	}
	if encoding_format !in ['float', 'base64', 'multivector_f16'] {
		return err_resp(.bad_request, "Unsupported encoding_format '${encoding_format}'; expected 'float', 'base64', or 'multivector_f16'", 'invalid_request_error')
	}
	pooling_mode := if p_any := req_map['pooling'] {
		p_any.str().trim_space().to_lower()
	} else {
		''
	}
	if pooling_mode == 'splade' {
		sl_any := req_map['splade_logits'] or {
			return err_resp(.bad_request, 'splade_logits required when pooling=splade', 'invalid_request_error')
		}
		seq_len_s := (req_map['seq_len'] or { json2.Any(0) }).int()
		vocab_size_s := (req_map['vocab_size'] or { json2.Any(0) }).int()
		sl_arr := sl_any.as_array()
		mut sl_f32 := []f32{cap: sl_arr.len}
		for item in sl_arr {
			sl_f32 << f32(item.f64())
		}
		sparse := cognition.pool_splade_max_then_log1p(sl_f32, seq_len_s, vocab_size_s) or {
			return err_resp(.bad_request, 'Invalid SPLADE input: ${err}', 'invalid_request_error')
		}
		verify_ref := (req_map['verify_ref'] or { json2.Any(false) }).bool()
		if verify_ref {
			ref_sparse := cognition.pool_splade_log1p_then_max_ref(sl_f32, seq_len_s, vocab_size_s) or {
				return err_resp(.internal_server_error, 'SPLADE reference check failed: ${err}', 'server_error')
			}
			if ref_sparse.len != sparse.len {
				return err_resp(.internal_server_error, 'SPLADE ref parity len mismatch: fast=${sparse.len} ref=${ref_sparse.len}', 'server_error')
			}
			for i, sw in sparse {
				rw := ref_sparse[i]
				if sw.token_id != rw.token_id || math.f32_bits(sw.weight) != math.f32_bits(rw.weight) {
					return err_resp(.internal_server_error, 'SPLADE ref parity mismatch at index ${i}', 'server_error')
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
			sb_s.write_string('${sanitize_f32(sw.weight):.6f}')
		}
		sb_s.write_string(']}]}')
		return json_resp(.ok, sb_s.str())
	}
	query_tmpl := (req_map['query_template'] or { json2.Any('') }).str()
	doc_tmpl := (req_map['doc_template'] or { json2.Any('') }).str()
	instruction := (req_map['instruction'] or { json2.Any('') }).str()
	collapse_ws := (req_map['collapse_whitespace'] or { json2.Any(false) }).bool()
	if query_tmpl.len > 0 || doc_tmpl.len > 0 || collapse_ws {
		prep_cfg := cognition.TextPrepConfig{
			query_template:      query_tmpl
			doc_template:        doc_tmpl
			trim_whitespace:     true
			collapse_whitespace: collapse_ws
		}
		mut prepped := []string{cap: inputs.len}
		for inp in inputs {
			p := cognition.apply_text_prep(prep_cfg, task_name == 'query', inp, instruction) or {
				return err_resp(.bad_request, 'Invalid text prep template: ${err}', 'invalid_request_error')
			}
			prepped << p
		}
		inputs = prepped.clone()
	}
	cfg := h.cfg_store.snapshot()
	eg2 := h.get_eg2_engine(cfg.model_dir) or {
		return err_resp(.bad_request, 'EmbeddingGemma-2 model not available at ${cfg.model_dir}: ${err}', 'unsupported_model')
	}
	task := if task_name == 'query' {
		model.Eg2EncodeTask.query
	} else {
		model.Eg2EncodeTask.document
	}
	vecs := eg2.encode_embeddings_task(inputs, dims, task) or {
		err_msg := '${err}'
		if err_msg.contains('dimension') {
			return err_resp(.bad_request, 'Invalid dimensions: ${err_msg}', 'invalid_dimension')
		}
		return err_resp(.internal_server_error, 'Embedding generation failed: ${err_msg}', 'embedding_failed')
	}
	mut prompt_toks := 0
	for inp in inputs {
		prompt_toks += h.encode_prompt(inp).len
	}
	mut sb := strings.new_builder(4096)
	sb.write_string('{"object":"list","data":[')
	if encoding_format == 'multivector_f16' {
		mut mv_batch := cognition.new_packed_f16_multivector_batch()
		for i, v in vecs {
			desc := mv_batch.append_item_f32(v, 1, v.len) or {
				return err_resp(.internal_server_error, 'multivector_f16 pack failed: ${err}', 'embedding_failed')
			}
			unpacked := mv_batch.unpack_item_f32(i) or {
				return err_resp(.internal_server_error, 'multivector_f16 unpack failed: ${err}', 'embedding_failed')
			}
			if i > 0 {
				sb.write_string(',')
			}
			slice_b64 := base64.encode(mv_batch.buffer[desc.byte_offset..desc.byte_offset + desc.byte_len])
			sb.write_string('{"object":"embedding","index":${i},"encoding_format":"multivector_f16","num_tokens":${desc.num_tokens},"token_dims":${unpacked.len},"embedding":${jstr(slice_b64)}}')
		}
	} else {
		for i, v in vecs {
			if i > 0 {
				sb.write_string(',')
			}
			if encoding_format == 'base64' {
				sb.write_string('{"object":"embedding","index":${i},"embedding":${jstr(encode_embedding_f32_base64(v))}}')
			} else {
				sb.write_string('{"object":"embedding","index":${i},"embedding":[')
				for j, f in v {
					if j > 0 {
						sb.write_string(',')
					}
					cf := sanitize_f32(f)
					sb.write_string('${cf:.6f}')
				}
				sb.write_string(']}')
			}
		}
	}
	sb.write_string('],"model":${jstr(cfg.served_name)},"usage":{"prompt_tokens":${prompt_toks},"total_tokens":${prompt_toks}}}')
	return json_resp(.ok, sb.str())
}

// ===== Unified Multi-Task Reranking POST /v1/rerank =====

struct RerankResult {
	index           int
	relevance_score f64
}

fn cosine_similarity(a []f32, b []f32) f64 {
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
	return sanitize_f64(dot / denom)
}

fn format_rerank_results_json(results []RerankResult, docs []string, doc_titles []string, limit int, return_documents bool) string {
	mut sb := strings.new_builder(512)
	sb.write_string('{"results":[')
	for i := 0; i < limit; i++ {
		if i > 0 {
			sb.write_string(',')
		}
		r := results[i]
		doc_part := if return_documents && r.index >= 0 && r.index < docs.len {
			title_part := if r.index < doc_titles.len && doc_titles[r.index].len > 0 {
				',"title":${jstr(doc_titles[r.index])}'
			} else {
				''
			}
			',"document":{"text":${jstr(docs[r.index])}${title_part}}'
		} else {
			''
		}
		sb.write_string('{"index":${r.index},"relevance_score":${sanitize_f64(r.relevance_score):.6f}${doc_part}}')
	}
	sb.write_string(']}')
	return sb.str()
}

fn (mut h Handler) handle_rerank(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/rerank', 'method_not_allowed')
	}
	req_map := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	query := (req_map['query'] or { json2.Any('') }).str()
	if query.len == 0 {
		return err_resp(.bad_request, 'query must be a non-empty string', 'invalid_request_error')
	}
	mut docs := []string{}
	mut doc_titles := []string{}
	if docs_any := req_map['documents'] {
		match docs_any {
			[]json2.Any {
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
		return err_resp(.bad_request, 'documents must be a non-empty array', 'invalid_request_error')
	}
	top_n := if tn := req_map['top_n'] { tn.int() } else { 0 }
	return_documents := if rd := req_map['return_documents'] {
		!(rd is json2.Null) && rd.bool()
	} else {
		false
	}
	dims := if d := req_map['dimensions'] { d.int() } else { 768 }
	if dims <= 0 || dims !in model.eg2_mrl_dims {
		return err_resp(.bad_request, 'Invalid dimensions ${dims}; supported dimensions are 128, 256, 512, 768', 'invalid_dimension')
	}
	cfg := h.cfg_store.snapshot()
	eg2 := h.get_eg2_engine(cfg.model_dir) or {
		return err_resp(.bad_request, 'EmbeddingGemma-2 model not available at ${cfg.model_dir}: ${err}', 'unsupported_model')
	}
	q_vecs := eg2.encode_queries([query], dims) or {
		return err_resp(.internal_server_error, 'Rerank query encoding failed: ${err}', 'rerank_failed')
	}
	doc_vecs := eg2.encode_documents(doc_titles, docs, dims) or {
		return err_resp(.internal_server_error, 'Rerank document encoding failed: ${err}', 'rerank_failed')
	}
	if q_vecs.len != 1 || doc_vecs.len != docs.len {
		return err_resp(.internal_server_error, 'Rerank encoding returned mismatched vector count', 'rerank_failed')
	}
	q_vec := q_vecs[0]
	mut results := []RerankResult{cap: docs.len}
	for i := 0; i < docs.len; i++ {
		results << RerankResult{
			index:           i
			relevance_score: sanitize_f64(cosine_similarity(q_vec, doc_vecs[i]))
		}
	}
	results.sort(a.relevance_score > b.relevance_score)
	limit := if top_n > 0 && top_n < results.len { top_n } else { results.len }
	return json_resp(.ok, format_rerank_results_json(results, docs, doc_titles, limit, return_documents))
}

// ===== Parity Endpoints: /tokenize, /detokenize, /apply-template, /props, /v1/status =====

fn (mut h Handler) handle_tokenize(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /tokenize', 'method_not_allowed')
	}
	req_map := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	text := (req_map['text'] or {
		req_map['prompt'] or { req_map['content'] or { json2.Any('') } }
	}).str()
	ids := if text.len > 0 { h.encode_prompt(text) } else { []u32{} }
	mut sb := strings.new_builder(ids.len * 6 + 32)
	sb.write_string('{"tokens":[')
	for i, id in ids {
		if i > 0 {
			sb.write_string(',')
		}
		sb.write_string('${id}')
	}
	sb.write_string('],"length":${ids.len}}')
	return json_resp(.ok, sb.str())
}

fn (mut h Handler) handle_detokenize(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /detokenize', 'method_not_allowed')
	}
	req_map := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut ids := []u32{}
	if toks_any := req_map['tokens'] {
		for item in toks_any.as_array() {
			iv := item.int()
			if iv >= 0 {
				ids << u32(iv)
			}
		}
	}
	mut decoded := ''
	if h.vocab_strs.len > 0 {
		mut inc := tokenizer.new_incremental_word_detokenizer(h.vocab_strs, false)
		mut streamed := strings.new_builder(ids.len * 4 + 8)
		for tid in ids {
			streamed.write_string(inc.step_token(tid))
		}
		inc.reset()
		reference := inc.decode_sequence_reference(ids)
		if streamed.str() != reference {
			return err_resp(.internal_server_error, 'incremental detokenizer diverged from reference', 'detokenize_parity_mismatch')
		}
		decoded = reference
	} else if tok := h.tok {
		decoded = tok.decode(ids)
	}
	return json_resp(.ok, '{"text":${jstr(decoded)}}')
}

fn (mut h Handler) handle_apply_template(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /apply-template', 'method_not_allowed')
	}
	req_map := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	msgs := parse_messages(req_map)
	tools := parse_tools(req_map)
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
		jres := cognition.render_chat_template_with_spans(custom_tpl, msgs, cognition.JinjaChatRenderOptions{
			add_generation_prompt: true
			enable_thinking:       enable_think
			pure_content:          !enable_think
			tools:                 tools
		}) or {
			return err_resp(.bad_request, 'Invalid chat_template: ${err}', 'invalid_request_error')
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
		return json_resp(.ok, '{"prompt":${jstr(jres.text)},"generation_spans":${sp_sb.str()}}')
	}
	rendered := tokenizer.render_chat_prompt(msgs, tools, enable_think, preserve_think, custom_tpl)
	return json_resp(.ok, '{"prompt":${jstr(rendered)}}')
}

fn (mut h Handler) handle_props_status(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	tel := h.get_telemetry_snapshot()
	sched_m := tel.sched_m
	total_pages := tel.total_pages
	used_pages := tel.used_pages
	free_pages := if total_pages >= used_pages { total_pages - used_pages } else { 0 }
	disk_bytes := tel.disk_bytes
	h.metrics.mu.@lock()
	http_active := h.metrics.active_jobs
	req_tot := h.metrics.requests_total
	h.metrics.mu.unlock()
	eff_kv := config.total_context_tokens(cfg)
	return json_resp(.ok, '{"status":"ok","served_name":${jstr(cfg.served_name)},"model":${jstr(cfg.served_name)},"epoch":${cfg.epoch},"cache_mode":${jstr(h.opts.cache_mode)},"sched_owner":${jstr(h.owner_mode.mode_str())},"max_seq_len":${cfg.max_seq_len},"max_batch_size":${cfg.max_batch_size},"total_kv_tokens":${eff_kv},"page_size":${cfg.page_size},"chunk_size":${cfg.chunk_size},"active_jobs":${sched_m.active_jobs},"http_active_jobs":${http_active},"prefill_jobs":${sched_m.prefill_jobs},"decode_jobs":${sched_m.decode_jobs},"requests_total":${req_tot},"kv_pages_total":${total_pages},"kv_pages_used":${used_pages},"kv_pages_free":${free_pages},"radix_cached_pages":${sched_m.radix_cached_pages},"prefix_ram_pages":${sched_m.prefix_ram_pages},"prefix_disk_pages":${sched_m.prefix_disk_pages},"prefix_ram_hits":${sched_m.prefix_ram_hits},"prefix_disk_hits":${sched_m.prefix_disk_hits},"disk_tier_bytes":${disk_bytes},"sysmem_kv_mb":${cfg.sysmem_kv_mb},"sysmem_recurrent_mb":${cfg.sysmem_recurrent_mb},"disk_cache_mb":${cfg.disk_cache_mb}}')
}
