module server

import crypto.sha256
import json2
import net.http
import time

// ===== D1-19: Ollama Discovery & Compatibility Routes =====

const ollama_compat_version = '0.6.8'

fn (mut h Handler) ollama_model_meta() (string, string, int, int, string, i64, string) {
	cfg := h.cfg_store.snapshot()
	name := if cfg.served_name.len > 0 { cfg.served_name } else { 'engine-synthesis' }
	arch := if h.opts.model != unsafe { nil } && h.opts.model.manifest.cfg.arch.len > 0 {
		h.opts.model.manifest.cfg.arch
	} else {
		'qwen4_exp'
	}
	vocab_sz := if h.opts.model != unsafe { nil } && h.opts.model.manifest.cfg.vocab_size > 0 {
		h.opts.model.manifest.cfg.vocab_size
	} else if h.vocab_strs.len > 0 {
		h.vocab_strs.len
	} else {
		151936
	}
	ctx_len := if cfg.max_seq_len > 0 { cfg.max_seq_len } else { 32768 }
	quant := if h.opts.cache_mode.len > 0 { h.opts.cache_mode } else { 'NVFP4' }
	digest := sha256.hexhash('${name}|${arch}|${ctx_len}|${quant}|${h.namespace_hash:016x}')
	mut size_bytes := i64(0)
	if h.opts.model != unsafe { nil } && h.opts.model.manifest.cfg.num_hidden_layers > 0 {
		mc := h.opts.model.manifest.cfg
		size_bytes = i64(mc.num_hidden_layers) * i64(mc.hidden_size) * i64(mc.hidden_size) * 2
	}
	if size_bytes <= 0 {
		size_bytes = i64(cfg.max_seq_len) * i64(1024) * i64(16)
	}
	return name, arch, vocab_sz, ctx_len, quant, size_bytes, digest
}

fn ollama_name_matches(requested string, served string) bool {
	req_t := requested.trim_space()
	if req_t.len == 0 {
		return true
	}
	if req_t == served {
		return true
	}
	if req_t.ends_with(':latest') && req_t[..req_t.len - 7] == served {
		return true
	}
	if served.ends_with(':latest') && served[..served.len - 7] == req_t {
		return true
	}
	return false
}

fn (mut h Handler) handle_ollama_root(req http.Request) http.Response {
	if req.method == .head {
		mut resp := text_resp(.ok, 'text/plain; charset=utf-8', '')
		resp.header.set(.content_length, '17')
		return resp
	}
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET or HEAD required on /', 'method_not_allowed')
	}
	return text_resp(.ok, 'text/plain; charset=utf-8', 'Ollama is running')
}

fn (mut h Handler) handle_ollama_version(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required on /api/version', 'method_not_allowed')
	}
	return json_resp(.ok, '{"version":${jstr(ollama_compat_version)}}')
}

fn (mut h Handler) handle_ollama_status(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required on /api/status', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	h.metrics.mu.@lock()
	active := h.metrics.active_jobs
	h.metrics.mu.unlock()
	return json_resp(.ok, '{"status":"ok","version":${jstr(ollama_compat_version)},"served_name":${jstr(cfg.served_name)},"active_jobs":${active}}')
}

fn (mut h Handler) handle_ollama_tags(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required on /api/tags', 'method_not_allowed')
	}
	name, arch, _, _, quant, size_bytes, digest := h.ollama_model_meta()
	now_iso := time.utc().format_rfc3339()
	mut buf := h.buf_pool.acquire(512)
	defer {
		h.buf_pool.release(mut buf)
	}
	payload := '{"models":[{"name":${jstr(name)},"model":${jstr(name)},"modified_at":${jstr(now_iso)},"size":${size_bytes},"digest":${jstr(digest)},"details":{"parent_model":"","format":"safetensors","family":${jstr(arch)},"families":[${jstr(arch)}],"parameter_size":"custom","quantization_level":${jstr(quant)}}}]}'
	buf << payload.bytes()
	return json_resp(.ok, buf.bytestr())
}

fn (mut h Handler) handle_ollama_ps(req http.Request) http.Response {
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET required on /api/ps', 'method_not_allowed')
	}
	name, arch, _, ctx_len, quant, size_bytes, digest := h.ollama_model_meta()
	exp_iso := time.utc().add(365 * 24 * time.hour).format_rfc3339()
	mut buf := h.buf_pool.acquire(512)
	defer {
		h.buf_pool.release(mut buf)
	}
	payload := '{"models":[{"name":${jstr(name)},"model":${jstr(name)},"size":${size_bytes},"digest":${jstr(digest)},"details":{"parent_model":"","format":"safetensors","family":${jstr(arch)},"families":[${jstr(arch)}],"parameter_size":"custom","quantization_level":${jstr(quant)}},"expires_at":${jstr(exp_iso)},"size_vram":${size_bytes},"context_length":${ctx_len}}]}'
	buf << payload.bytes()
	return json_resp(.ok, buf.bytestr())
}

fn (mut h Handler) handle_ollama_show(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /api/show', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut req_name := ''
	if nv := m['name'] {
		if !(nv is json2.Null) {
			req_name = nv.str().trim_space()
		}
	}
	if req_name.len == 0 {
		if mv := m['model'] {
			if !(mv is json2.Null) {
				req_name = mv.str().trim_space()
			}
		}
	}
	name, arch, vocab_sz, ctx_len, quant, _, _ := h.ollama_model_meta()
	if req_name.len > 0 && !ollama_name_matches(req_name, name) {
		return err_resp(.not_found, 'model `${req_name}` not found', 'model_not_found')
	}
	has_vision := h.opts.model != unsafe { nil } && h.opts.model.has_vision_encoder()
	mut caps := ['"completion"', '"tools"', '"thinking"']
	if has_vision {
		caps << '"vision"'
	}
	now_iso := time.utc().format_rfc3339()
	cfg := h.cfg_store.snapshot()
	modelfile := 'FROM ${name}\nPARAMETER num_ctx ${ctx_len}\n'
	params_txt := 'num_ctx ${ctx_len}\nnum_batch ${cfg.max_batch_size}'
	body := '{"modelfile":${jstr(modelfile)},"parameters":${jstr(params_txt)},"template":"{{ .Prompt }}","details":{"parent_model":"","format":"safetensors","family":${jstr(arch)},"families":[${jstr(arch)}],"parameter_size":"custom","quantization_level":${jstr(quant)}},"model_info":{"general.architecture":${jstr(arch)},"general.context_length":${ctx_len},"general.vocab_size":${vocab_sz}},"capabilities":[${caps.join(',')}],"modified_at":${jstr(now_iso)}}'
	return json_resp(.ok, body)
}
