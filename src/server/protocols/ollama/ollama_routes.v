// Pure OHS+ACL translator for Ollama discovery and compatibility routes.
// Zero Handler receiver and zero server.infra dependency: uses only stdlib.
module ollama

import crypto.sha256
import json2
import net.http
import time

pub const ollama_compat_version = '0.6.8'

// OllamaModelMeta carries the model/runtime metadata needed to render Ollama
// responses without coupling this protocol translator to Handler or model packages.
pub struct OllamaModelMeta {
pub:
	served_name       string
	arch              string
	vocab_size        int
	max_seq_len       int
	max_batch_size    int
	quant_level       string
	namespace_hash    u64
	num_hidden_layers int
	hidden_size       int
	has_vision        bool
	active_jobs       int
}

pub struct OllamaResolvedMeta {
pub:
	name       string
	arch       string
	vocab_size int
	ctx_len    int
	quant      string
	size_bytes i64
	digest     string
}

fn ollama_jstr(s string) string {
	return json2.encode(s)
}

fn ollama_json_resp(status http.Status, body string) http.Response {
	return http.new_response(
		status: status
		header: http.new_header(key: .content_type, value: 'application/json')
		body:   body
	)
}

fn ollama_text_resp(status http.Status, content_type string, body string) http.Response {
	return http.new_response(
		status: status
		header: http.new_header(key: .content_type, value: content_type)
		body:   body
	)
}

fn ollama_err_resp(status http.Status, msg string, code string) http.Response {
	return ollama_json_resp(status, '{"error":{"message":${ollama_jstr(msg)},"type":"invalid_request_error","code":${ollama_jstr(code)}}}')
}

pub fn resolve_ollama_model_meta(m &OllamaModelMeta) OllamaResolvedMeta {
	name := if m.served_name.len > 0 { m.served_name } else { 'engine-synthesis' }
	arch := if m.arch.len > 0 { m.arch } else { 'qwen4_exp' }
	vocab_sz := if m.vocab_size > 0 { m.vocab_size } else { 151936 }
	ctx_len := if m.max_seq_len > 0 { m.max_seq_len } else { 32768 }
	quant := if m.quant_level.len > 0 { m.quant_level } else { 'NVFP4' }
	digest := sha256.hexhash('${name}|${arch}|${ctx_len}|${quant}|${m.namespace_hash:016x}')
	mut size_bytes := i64(0)
	if m.num_hidden_layers > 0 && m.hidden_size > 0 {
		size_bytes = i64(m.num_hidden_layers) * i64(m.hidden_size) * i64(m.hidden_size) * 2
	}
	if size_bytes <= 0 {
		size_bytes = i64(ctx_len) * i64(1024) * i64(16)
	}
	return OllamaResolvedMeta{
		name:       name
		arch:       arch
		vocab_size: vocab_sz
		ctx_len:    ctx_len
		quant:      quant
		size_bytes: size_bytes
		digest:     digest
	}
}

pub fn ollama_name_matches(requested string, served string) bool {
	req_t := requested.trim_space()
	if req_t.len == 0 || req_t == served {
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

pub fn handle_ollama_root(req http.Request) http.Response {
	if req.method == .head {
		mut resp := ollama_text_resp(.ok, 'text/plain; charset=utf-8', '')
		resp.header.set(.content_length, '17')
		return resp
	}
	if req.method != .get {
		return ollama_err_resp(.method_not_allowed, 'GET or HEAD required on /', 'method_not_allowed')
	}
	return ollama_text_resp(.ok, 'text/plain; charset=utf-8', 'Ollama is running')
}

pub fn handle_ollama_version(req http.Request) http.Response {
	if req.method != .get {
		return ollama_err_resp(.method_not_allowed, 'GET required on /api/version', 'method_not_allowed')
	}
	return ollama_json_resp(.ok, '{"version":${ollama_jstr(ollama_compat_version)}}')
}

pub fn handle_ollama_status(req http.Request, meta &OllamaModelMeta) http.Response {
	if req.method != .get {
		return ollama_err_resp(.method_not_allowed, 'GET required on /api/status', 'method_not_allowed')
	}
	return ollama_json_resp(.ok, '{"status":"ok","version":${ollama_jstr(ollama_compat_version)},"served_name":${ollama_jstr(meta.served_name)},"active_jobs":${meta.active_jobs}}')
}

pub fn handle_ollama_tags(req http.Request, meta &OllamaModelMeta) http.Response {
	if req.method != .get {
		return ollama_err_resp(.method_not_allowed, 'GET required on /api/tags', 'method_not_allowed')
	}
	rm := resolve_ollama_model_meta(meta)
	now_iso := time.utc().format_rfc3339()
	payload := '{"models":[{"name":${ollama_jstr(rm.name)},"model":${ollama_jstr(rm.name)},"modified_at":${ollama_jstr(now_iso)},"size":${rm.size_bytes},"digest":${ollama_jstr(rm.digest)},"details":{"parent_model":"","format":"safetensors","family":${ollama_jstr(rm.arch)},"families":[${ollama_jstr(rm.arch)}],"parameter_size":"custom","quantization_level":${ollama_jstr(rm.quant)}}}]}'
	return ollama_json_resp(.ok, payload)
}

pub fn handle_ollama_ps(req http.Request, meta &OllamaModelMeta) http.Response {
	if req.method != .get {
		return ollama_err_resp(.method_not_allowed, 'GET required on /api/ps', 'method_not_allowed')
	}
	rm := resolve_ollama_model_meta(meta)
	exp_iso := time.utc().add(365 * 24 * time.hour).format_rfc3339()
	payload := '{"models":[{"name":${ollama_jstr(rm.name)},"model":${ollama_jstr(rm.name)},"size":${rm.size_bytes},"digest":${ollama_jstr(rm.digest)},"details":{"parent_model":"","format":"safetensors","family":${ollama_jstr(rm.arch)},"families":[${ollama_jstr(rm.arch)}],"parameter_size":"custom","quantization_level":${ollama_jstr(rm.quant)}},"expires_at":${ollama_jstr(exp_iso)},"size_vram":${rm.size_bytes},"context_length":${rm.ctx_len}}]}'
	return ollama_json_resp(.ok, payload)
}

pub fn handle_ollama_show(req http.Request, meta &OllamaModelMeta) http.Response {
	if req.method != .post {
		return ollama_err_resp(.method_not_allowed, 'POST required on /api/show', 'method_not_allowed')
	}
	dec := json2.decode[json2.Any](req.data) or {
		return ollama_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	if dec !is map[string]json2.Any {
		return ollama_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	m := dec as map[string]json2.Any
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
	rm := resolve_ollama_model_meta(meta)
	if req_name.len > 0 && !ollama_name_matches(req_name, rm.name) {
		return ollama_err_resp(.not_found, 'model `${req_name}` not found', 'model_not_found')
	}
	mut caps := ['"completion"', '"tools"', '"thinking"']
	if meta.has_vision {
		caps << '"vision"'
	}
	now_iso := time.utc().format_rfc3339()
	modelfile := 'FROM ${rm.name}\nPARAMETER num_ctx ${rm.ctx_len}\n'
	params_txt := 'num_ctx ${rm.ctx_len}\nnum_batch ${meta.max_batch_size}'
	body := '{"modelfile":${ollama_jstr(modelfile)},"parameters":${ollama_jstr(params_txt)},"template":"{{ .Prompt }}","details":{"parent_model":"","format":"safetensors","family":${ollama_jstr(rm.arch)},"families":[${ollama_jstr(rm.arch)}],"parameter_size":"custom","quantization_level":${ollama_jstr(rm.quant)}},"model_info":{"general.architecture":${ollama_jstr(rm.arch)},"general.context_length":${rm.ctx_len},"general.vocab_size":${rm.vocab_size}},"capabilities":[${caps.join(',')}],"modified_at":${ollama_jstr(now_iso)}}'
	return ollama_json_resp(.ok, body)
}
