// Scope: Unit tests for pure Ollama OHS+ACL discovery and compatibility route translators.
// Targets: resolve_ollama_model_meta, ollama_name_matches, handle_ollama_{root,version,status,tags,ps,show}.
// Invariants: method enforcement, :latest matching, vision capability flag, and valid JSON metadata output.
module ollama

import net.http

fn test_ollama_name_matching_and_meta_defaults() {
	assert ollama_name_matches('', 'qwen4-exp')
	assert ollama_name_matches('qwen4-exp', 'qwen4-exp')
	assert ollama_name_matches('qwen4-exp:latest', 'qwen4-exp')
	assert ollama_name_matches('qwen4-exp', 'qwen4-exp:latest')
	assert !ollama_name_matches('other-model', 'qwen4-exp')
	rm := resolve_ollama_model_meta(&OllamaModelMeta{
		served_name:       'test-mdl'
		arch:              'qwen4_exp'
		vocab_size:        32000
		max_seq_len:       4096
		max_batch_size:    4
		quant_level:       'NVFP4'
		num_hidden_layers: 8
		hidden_size:       256
	})
	assert rm.name == 'test-mdl'
	assert rm.digest.len == 64
	assert rm.size_bytes == i64(8) * 256 * 256 * 2
}

fn test_ollama_routes_contracts() {
	meta := OllamaModelMeta{
		served_name:    'qwen4-exp'
		arch:           'qwen4_exp'
		vocab_size:     151936
		max_seq_len:    32768
		max_batch_size: 8
		quant_level:    'NVFP4'
		has_vision:     true
		active_jobs:    2
	}
	r_head := handle_ollama_root(http.Request{ method: .head, url: '/' })
	assert r_head.status_code == 200
	assert r_head.header.get(.content_length) or { '' } == '17'
	r_bad := handle_ollama_root(http.Request{ method: .post, url: '/' })
	assert r_bad.status_code == 405
	r_ver := handle_ollama_version(http.Request{ method: .get, url: '/api/version' })
	assert r_ver.status_code == 200
	assert r_ver.body.contains(ollama_compat_version)
	r_st := handle_ollama_status(http.Request{ method: .get, url: '/api/status' }, &meta)
	assert r_st.status_code == 200
	assert r_st.body.contains('"active_jobs":2')
	r_tags := handle_ollama_tags(http.Request{ method: .get, url: '/api/tags' }, &meta)
	assert r_tags.status_code == 200
	assert r_tags.body.contains('"qwen4-exp"')
	r_ps := handle_ollama_ps(http.Request{ method: .get, url: '/api/ps' }, &meta)
	assert r_ps.status_code == 200
	assert r_ps.body.contains('"context_length":32768')
	r_show_ok := handle_ollama_show(http.Request{
		method: .post
		url:    '/api/show'
		data:   '{"model":"qwen4-exp:latest"}'
	}, &meta)
	assert r_show_ok.status_code == 200
	assert r_show_ok.body.contains('"vision"')
	r_show_404 := handle_ollama_show(http.Request{
		method: .post
		url:    '/api/show'
		data:   '{"model":"unknown-model"}'
	}, &meta)
	assert r_show_404.status_code == 404
}
