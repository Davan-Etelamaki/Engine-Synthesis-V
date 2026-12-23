module server

import config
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
	mut bytes := []u8{cap: ids.len}
	for id in ids {
		if id > 0 && id <= 256 {
			bytes << u8(id - 1)
		}
	}
	return bytes.bytestr()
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
	cfg := h.cfg_store.snapshot()
	eg2 := h.get_eg2_engine(cfg.model_dir) or {
		return err_resp(.bad_request, 'EmbeddingGemma-2 model not available at ${cfg.model_dir}: ${err}', 'unsupported_model')
	}
	task := if task_name == 'query' { model.Eg2EncodeTask.query } else { model.Eg2EncodeTask.document }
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
	for i, v in vecs {
		if i > 0 {
			sb.write_string(',')
		}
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
	mut sb := strings.new_builder(512)
	sb.write_string('{"results":[')
	for i := 0; i < limit; i++ {
		if i > 0 {
			sb.write_string(',')
		}
		r := results[i]
		sb.write_string('{"index":${r.index},"relevance_score":${sanitize_f64(r.relevance_score):.6f}}')
	}
	sb.write_string(']}')
	return json_resp(.ok, sb.str())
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
	rendered := tokenizer.render_chat_prompt(msgs, tools, enable_think, preserve_think, custom_tpl)
	return json_resp(.ok, '{"prompt":${jstr(rendered)}}')
}

fn (mut h Handler) handle_props_status(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	mut total_pages := 0
	mut free_pages := 0
	mut disk_bytes := u64(0)
	mut sched_m := h.sched.metrics()
	mut pt_ref := h.pt
	mut disk_ref := h.disk
	mut sched_ref := h.sched
	mut tp_ptr := &total_pages
	mut fp_ptr := &free_pages
	mut db_ptr := &disk_bytes
	mut sm_ptr := &sched_m
	h.run_serialized(fn [mut pt_ref, mut disk_ref, mut sched_ref, mut tp_ptr, mut fp_ptr, mut db_ptr, mut sm_ptr] () {
		unsafe {
			*tp_ptr = pt_ref.pages.len
			*fp_ptr = pt_ref.free_list.len
			*db_ptr = if disk_ref != unsafe { nil } { disk_ref.stats().used_bytes } else { u64(0) }
			*sm_ptr = sched_ref.metrics()
		}
	})
	used_pages := total_pages - free_pages
	h.metrics.mu.@lock()
	http_active := h.metrics.active_jobs
	req_tot := h.metrics.requests_total
	h.metrics.mu.unlock()
	eff_kv := config.total_context_tokens(cfg)
	return json_resp(.ok, '{"status":"ok","served_name":${jstr(cfg.served_name)},"model":${jstr(cfg.served_name)},"epoch":${cfg.epoch},"cache_mode":${jstr(h.opts.cache_mode)},"sched_owner":${jstr(h.owner_mode.mode_str())},"max_seq_len":${cfg.max_seq_len},"max_batch_size":${cfg.max_batch_size},"total_kv_tokens":${eff_kv},"page_size":${cfg.page_size},"chunk_size":${cfg.chunk_size},"active_jobs":${sched_m.active_jobs},"http_active_jobs":${http_active},"prefill_jobs":${sched_m.prefill_jobs},"decode_jobs":${sched_m.decode_jobs},"requests_total":${req_tot},"kv_pages_total":${total_pages},"kv_pages_used":${used_pages},"kv_pages_free":${free_pages},"radix_cached_pages":${sched_m.radix_cached_pages},"prefix_ram_pages":${sched_m.prefix_ram_pages},"prefix_disk_pages":${sched_m.prefix_disk_pages},"prefix_ram_hits":${sched_m.prefix_ram_hits},"prefix_disk_hits":${sched_m.prefix_disk_hits},"disk_tier_bytes":${disk_bytes},"sysmem_kv_mb":${cfg.sysmem_kv_mb},"sysmem_recurrent_mb":${cfg.sysmem_recurrent_mb},"disk_cache_mb":${cfg.disk_cache_mb}}')
}
