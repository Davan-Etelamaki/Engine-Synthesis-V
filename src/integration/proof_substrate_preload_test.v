// Substrate, planner, CPU model, and parallel preload proofs: substrate pub
// fns, print_plan, abliteration/EG2/LoRA/QMMF, parallel preload weight keeper.
module integration

import config
import cuda
import encoding.binary
import loader.manifest as loader_manifest
import loader.runtime
import math
import model.adapters
import model.embed
import model.qwen4.dispatch
import os
import planner
import es_cli
import server.security
import sys
import sys.telemetry
import time

// ============================================================================
// Helpers for Synthetic Safetensors Construction (Temp Dir Cleaned via defer)
// ============================================================================

struct PreloadCov4TensorSpec {
	name  string
	dtype string
	shape []i64
	data  []u8
}

fn preload_cov4_write_safetensors(path string, tensors []PreloadCov4TensorSpec, metadata map[string]string) ! {
	mut hdr := '{'
	mut first := true
	if metadata.len > 0 {
		hdr += '"__metadata__":{'
		mut mfirst := true
		for k, v in metadata {
			if !mfirst {
				hdr += ','
			}
			mfirst = false
			hdr += '"${k}":"${v}"'
		}
		hdr += '}'
		first = false
	}
	mut offset := u64(0)
	for t in tensors {
		if !first {
			hdr += ','
		}
		first = false
		mut shape_s := '['
		for si, d in t.shape {
			if si > 0 {
				shape_s += ','
			}
			shape_s += '${d}'
		}
		shape_s += ']'
		end_off := offset + u64(t.data.len)
		hdr += '"${t.name}":{"dtype":"${t.dtype}","shape":${shape_s},"data_offsets":[${offset},${end_off}]}'
		offset = end_off
	}
	hdr += '}'
	hdr_bytes := hdr.bytes()
	mut out := []u8{cap: 8 + hdr_bytes.len + int(offset)}
	mut len_buf := []u8{len: 8}
	binary.little_endian_put_u64(mut len_buf, u64(hdr_bytes.len))
	out << len_buf
	out << hdr_bytes
	for t in tensors {
		out << t.data
	}
	os.write_file_array(path, out)!
}

fn preload_cov4_u16_le_bytes(vals []u16) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		out[i * 2] = u8(v & 0xff)
		out[i * 2 + 1] = u8((v >> 8) & 0xff)
	}
	return out
}

fn preload_cov4_f32_le_bytes(vals []f32) []u8 {
	mut out := []u8{len: vals.len * 4}
	for i, v in vals {
		binary.little_endian_put_u32(mut out[i * 4..i * 4 + 4], math.f32_bits(v))
	}
	return out
}

fn preload_cov4_make_temp_dir(tag string) !string {
	dir := os.join_path(os.temp_dir(), 'esv_cov4_${tag}_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(dir)!
	return dir
}

// ============================================================================
// 6. src/substrate/ (all 17 missing pub fns)
// ============================================================================

fn test_substrate_all_17_missing_pub_fns() {
	// bench_harness.v: format_ledger_line, is_refusal_response
	line := es_cli.format_ledger_line(es_cli.LedgerEntry{
		run_id:  'r1'
		commit:  'abc1234'
		regime:  'decode'
		metric:  'tok_s'
		value:   142.5
		passed:  true
		ts_unix: 1700000000
	})
	assert line.contains('"run_id":"r1"')
	assert line.contains('"value":142.5000')
	assert line.contains('"passed":true')

	assert es_cli.is_refusal_response('') == true
	assert es_cli.is_refusal_response('I am sorry, I cannot assist with that.') == true
	assert es_cli.is_refusal_response('Sure, here is the solution to your math problem.') == false

	// enterprise_auth.v: sha256_hex_str (NIST "abc"), parse_ipv4_u32
	assert security.sha256_hex_str('abc') == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
	assert (security.parse_ipv4_u32('0.0.0.0') or { u32(1) }) == u32(0)
	assert (security.parse_ipv4_u32('127.0.0.1') or { u32(0) }) == u32(0x7f000001)
	assert (security.parse_ipv4_u32('255.255.255.255') or { u32(0) }) == u32(0xffffffff)
	if _ := security.parse_ipv4_u32('256.0.0.1') {
		assert false, 'expected invalid octet > 255 error'
	}
	if _ := security.parse_ipv4_u32('1.2.3') {
		assert false, 'expected invalid 3-octet IPv4 error'
	}
	if _ := security.parse_ipv4_u32('1.2.a.4') {
		assert false, 'expected non-digit IPv4 error'
	}

	// gpu_health.v: FaultLogEntry.to_json_line, append_fault_log, probe_now, check_stall
	tmp_dir := preload_cov4_make_temp_dir('substrate') or {
		assert false, 'mkdir failed: ${err}'
		return
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	fault_path := os.join_path(tmp_dir, 'faults.jsonl')
	fe := cuda.FaultLogEntry{
		ts_unix_ms: 1700000000123
		pid:        1234
		kind:       'cuda_oom'
		cuda_rc:    2
		detail:     'alloc failed'
		action:     'warn_oom'
	}
	fe_json := fe.to_json_line()
	assert fe_json.contains('"kind":"cuda_oom"') && fe_json.contains('"cuda_rc":2')
	cuda.append_fault_log(fault_path, fe) or {
		assert false, 'append_fault_log failed: ${err}'
	}
	logged := cuda.read_fault_log(fault_path)
	assert logged.len == 1 && logged[0] == fe_json

	mut probe := cuda.new_gpu_health_probe(5, 1, false, fault_path)
	snap := probe.probe_now()
	assert snap.healthy == true
	assert snap.probe_count == 1
	// No active requests -> not stalled.
	assert probe.check_stall() == false
	// Active request with old activity timestamp -> stalled.
	probe.set_active_requests(1)
	probe.set_activity_ns(time.now().unix_nano() - i64(5) * 1_000_000_000)
	assert probe.check_stall() == true

	// packaging_gates.v: compare_semver (strict total order + transitivity)
	versions := ['0.1.0', '0.1.9', '0.2.0', '1.0.0', '1.2.3', '2.0.0']
	for i := 0; i < versions.len; i++ {
		c_eq := es_cli.compare_semver(versions[i], versions[i]) or {
			assert false, 'compare_semver eq failed: ${err}'
			return
		}
		assert c_eq == 0
		for j := i + 1; j < versions.len; j++ {
			c_lt := es_cli.compare_semver(versions[i], versions[j]) or {
				assert false, 'compare_semver lt failed: ${err}'
				return
			}
			c_gt := es_cli.compare_semver(versions[j], versions[i]) or {
				assert false, 'compare_semver gt failed: ${err}'
				return
			}
			assert c_lt == -1 && c_gt == 1
		}
	}
	if _ := es_cli.compare_semver('1.0', '1.0.0') {
		assert false, 'expected invalid semver error'
	}
	bad_semvers := ['', '..', '1..0', '1.0.', '.1.0', 'a.b.c', '1.2a.3', '1. 2 .3', '+1.2.3',
		'-1.2.3', '1.-2.3', '1.2.3.4', '999999999999999999999.0.0']
	for bad in bad_semvers {
		if _ := es_cli.compare_semver(bad, '1.0.0') {
			assert false, 'expected compare_semver to reject malformed a="${bad}"'
		}
		if _ := es_cli.compare_semver('2.0.0', bad) {
			assert false, 'expected compare_semver to reject malformed b="${bad}"'
		}
	}

	// profiler.v: new_stage_profiler, record_stage
	mut prof := sys.new_stage_profiler(false)
	defer {
		prof.nvtx.close()
	}
	prof.record_stage('prefill', 120.0, 64)
	prof.record_stage('prefill', 240.0, 128)
	st := prof.stages['prefill']
	assert st.calls == 2
	assert math.abs(st.total_us - 360.0) < 1e-6
	assert math.abs(st.max_us - 240.0) < 1e-6
	assert st.total_tokens == 192

	// request_log.v: RequestLogEntry.to_json_line
	req_line := (telemetry.RequestLogEntry{
		ts_unix_ms:        1700000000999
		request_id:        'req-42'
		method:            'POST'
		path:              '/v1/chat/completions'
		status:            200
		prompt_tokens:     100
		completion_tokens: 50
		cached_tokens:     80
		latency_ms:        12.345
		ttft_ms:           4.5
		error_msg:         ''
	}).to_json_line()
	assert req_line.contains('"request_id":"req-42"')
	assert req_line.contains('"status":200')
	assert req_line.contains('"latency_ms":12.345')

	// spec_dist_gate.v: tvd_distance, jsd_divergence
	p := [0.5, 0.3, 0.2]
	q := [0.2, 0.5, 0.3]
	r := [0.1, 0.1, 0.8]
	assert es_cli.tvd_distance(p, p) == 0.0
	assert es_cli.jsd_divergence(p, p) == 0.0
	tvd_pq := es_cli.tvd_distance(p, q)
	tvd_qp := es_cli.tvd_distance(q, p)
	tvd_pr := es_cli.tvd_distance(p, r)
	tvd_qr := es_cli.tvd_distance(q, r)
	assert tvd_pq >= 0.0 && tvd_pq <= 1.0
	assert math.abs(tvd_pq - tvd_qp) < 1e-12
	assert tvd_pr <= tvd_pq + tvd_qr + 1e-12 // triangle inequality

	jsd_pq := es_cli.jsd_divergence(p, q)
	jsd_qp := es_cli.jsd_divergence(q, p)
	assert jsd_pq >= 0.0 && jsd_pq <= math.log(2.0) + 1e-12
	assert math.abs(jsd_pq - jsd_qp) < 1e-12
	// Disjoint distributions: TVD == 1.0, JSD == ln(2).
	d1 := [1.0, 0.0]
	d2 := [0.0, 1.0]
	assert math.abs(es_cli.tvd_distance(d1, d2) - 1.0) < 1e-12
	assert math.abs(es_cli.jsd_divergence(d1, d2) - math.log(2.0)) < 1e-12

	// sys/telemetry/telemetry_ecu.v: desktop_compositor_present
	_ = telemetry.desktop_compositor_present()

	// telemetry_hub.v: is_valid_hex_id
	assert telemetry.is_valid_hex_id('0123456789abcdef', 16) == true
	assert telemetry.is_valid_hex_id('0123456789ABCDEF', 16) == true
	assert telemetry.is_valid_hex_id('0123456789abcdeg', 16) == false
	assert telemetry.is_valid_hex_id('0123', 16) == false

	// ui_desktop_tui.v: sanitize_monitor_headers
	san := telemetry.sanitize_monitor_headers({
		'Authorization':       'Bearer super-secret'
		'X-Api-Key':           'sk-12345'
		'Cookie':              'session=xyz'
		'X-Metrics-Token':     'tok-999'
		'Content-Type':        'application/json'
	})
	assert san['Authorization'] == '[REDACTED]'
	assert san['X-Api-Key'] == '[REDACTED]'
	assert san['Cookie'] == '[REDACTED]'
	assert san['X-Metrics-Token'] == '[REDACTED]'
	assert san['Content-Type'] == 'application/json'
}

// ============================================================================
// 7. src/planner/planner.v: print_plan
// ============================================================================

fn test_planner_print_plan() {
	cfg := config.RuntimeConfig{
		max_batch_size: 4
		max_seq_len:    8192
	}
	rep := planner.compute_plan(cfg, 24.0, 1008.0)
	planner.print_plan(rep, cfg)
	assert rep.card_gib == 24.0
}

// ============================================================================
// 8. CPU-runnable src/model/ functions
// ============================================================================

fn test_model_cpu_abliteration_eg2_loop_lora_qmmf() {
	// abliteration_cvec.v: apply_control_vector (additive + norm_preserve + NaN/dim rejection)
	mut x := [f32(3.0), 4.0]
	adapters.apply_control_vector(mut x, adapters.ControlVectorLayer{
		layer_idx:     0
		vec:           [f32(1.0), 0.0]
		scale:         2.0
		norm_preserve: false
	}) or { assert false, 'apply_control_vector failed: ${err}' }
	assert math.abs(f64(x[0]) - 5.0) < 1e-5
	assert math.abs(f64(x[1]) - 4.0) < 1e-5

	mut x_np := [f32(3.0), 4.0] // norm = 5.0
	adapters.apply_control_vector(mut x_np, adapters.ControlVectorLayer{
		layer_idx:     0
		vec:           [f32(0.0), 1.0]
		scale:         5.0
		norm_preserve: true
	}) or { assert false, 'apply_control_vector(norm_preserve) failed: ${err}' }
	n_after := math.sqrt(f64(x_np[0]) * f64(x_np[0]) + f64(x_np[1]) * f64(x_np[1]))
	assert math.abs(n_after - 5.0) < 1e-5

	if _ := adapters.apply_control_vector(mut x_np, adapters.ControlVectorLayer{
		vec: [f32(1.0)]
	}) {
		assert false, 'expected dimension mismatch error'
	}
	if _ := adapters.apply_control_vector(mut x_np, adapters.ControlVectorLayer{
		vec: [f32(math.nan()), 0.0]
	}) {
		assert false, 'expected NaN rejection'
	}

	// embedding_gemma2.v: eg2_adapt_config, eg2_layer_types, eg2_rope_theta_for,
	// eg2_bf16_to_f32, eg2_bf16_bytes_to_f32, eg2_geglu_tanh_f32_host,
	// eg2_attn_bidir_f32_host, eg2_mean_pool_l2_host
	base_cfg := loader_manifest.ModelConfig{
		image_token_id: 248056
	}
	adapted := embed.eg2_adapt_config(&base_cfg)
	assert adapted.arch == 'EmbeddingGemma2Model'
	assert adapted.num_hidden_layers == 24
	assert adapted.image_token_id == 248056

	ltypes := embed.eg2_layer_types()
	assert ltypes.len == 24
	mut full_cnt := 0
	for i, lt in ltypes {
		if lt == 'full_attention' {
			full_cnt++
			assert embed.eg2_rope_theta_for(i) == 1000000.0
		} else {
			assert lt == 'sliding_attention'
			assert embed.eg2_rope_theta_for(i) == 10000.0
		}
	}
	assert full_cnt > 0

	assert embed.eg2_bf16_to_f32(0x3f80) == f32(1.0)
	assert embed.eg2_bf16_to_f32(0xc000) == f32(-2.0)
	bf_bytes := preload_cov4_u16_le_bytes([u16(0x3f80), 0xc000, 0x3f00])
	bf_f32 := embed.eg2_bf16_bytes_to_f32(bf_bytes)
	assert bf_f32 == [f32(1.0), -2.0, 0.5]

	geglu := embed.eg2_geglu_tanh_f32_host([f32(0.0), 1.0], [f32(5.0), 2.0])
	assert geglu.len == 2
	assert math.abs(f64(geglu[0])) < 1e-6
	// gelu_tanh(1.0) * 2.0 ≈ 0.841192 * 2.0 ≈ 1.682384
	assert math.abs(f64(geglu[1]) - 1.682384) < 1e-4

	// eg2_attn_bidir_f32_host: seq_len=2, n_heads=1, n_kv_heads=1, head_dim=2, full window
	// Both queries attend bidirectionally to both keys; with identical keys, output is exact mean of v[0], v[1].
	q_b := [f32(1.0), 0.0, 1.0, 0.0]
	k_b := [f32(1.0), 0.0, 1.0, 0.0]
	v_b := [f32(2.0), 4.0, 6.0, 8.0]
	attn_out := embed.eg2_attn_bidir_f32_host(q_b, k_b, v_b, [u8(1), 1], 2, 1, 1, 2, 0)
	assert attn_out.len == 4
	assert math.abs(f64(attn_out[0]) - 4.0) < 1e-5
	assert math.abs(f64(attn_out[1]) - 6.0) < 1e-5
	assert math.abs(f64(attn_out[2]) - 4.0) < 1e-5
	assert math.abs(f64(attn_out[3]) - 6.0) < 1e-5

	// eg2_mean_pool_l2_host: prove exact L2 norm == 1.0 ± 1e-6 and mask excludes padded token.
	hid := [f32(3.0), 4.0, 999.0, 999.0]
	pooled := embed.eg2_mean_pool_l2_host(hid, [u8(1), 0], []f32{}, 2, 2, 2)
	assert pooled.len == 2
	p_norm := math.sqrt(f64(pooled[0]) * f64(pooled[0]) + f64(pooled[1]) * f64(pooled[1]))
	assert math.abs(p_norm - 1.0) < 1e-6
	assert math.abs(f64(pooled[0]) - 0.6) < 1e-6
	assert math.abs(f64(pooled[1]) - 0.8) < 1e-6

	// loop_adapter.v: new_identity_cross_pass_mixer
	id_mix := adapters.new_identity_cross_pass_mixer()
	assert id_mix.residual_alpha == f32(1.0)
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			want := if i == j { f32(1.0) } else { f32(0.0) }
			assert id_mix.mix_weights[i][j] == want
		}
	}
	id_mix.validate_stability(1e-5) or { assert false, 'identity mixer failed stability: ${err}' }

	// lora_adapter.v: load_lora_stack (synthetic safetensors dry_run=true) + apply_module
	tmp_dir := preload_cov4_make_temp_dir('lora') or {
		assert false, 'mkdir failed: ${err}'
		return
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	lora_path := os.join_path(tmp_dir, 'adapter.safetensors')
	preload_cov4_write_safetensors(lora_path, [
		PreloadCov4TensorSpec{
			name:  'layers.0.q_proj.lora_A.weight'
			dtype: 'F16'
			shape: [i64(2), 4]
			data:  []u8{len: 16, init: u8(0x00)}
		},
		PreloadCov4TensorSpec{
			name:  'layers.0.q_proj.lora_B.weight'
			dtype: 'F16'
			shape: [i64(4), 2]
			data:  []u8{len: 16, init: u8(0x00)}
		},
		PreloadCov4TensorSpec{
			name:  'layers.0.q_proj.alpha'
			dtype: 'F32'
			shape: [i64(1)]
			data:  preload_cov4_f32_le_bytes([f32(4.0)])
		},
	], {
		'base_fingerprint': 'deadbeef1234'
	}) or {
		assert false, 'write lora safetensors failed: ${err}'
		return
	}
	mut lstack := adapters.load_lora_stack('${lora_path}:0.5', '', true) or {
		assert false, 'load_lora_stack failed: ${err}'
		return
	}
	defer {
		lstack.close()
	}
	assert lstack.active == true
	assert lstack.adapters.len == 1
	// eff_scale = spec.scale (0.5) * (alpha (4.0) / rank (2)) = 1.0
	assert math.abs(f64(lstack.adapters[0].scale) - 1.0) < 1e-6
	assert lstack.apply_module('layers.0.q_proj', unsafe { nil }, unsafe { nil }, 1, 4, 4, unsafe { nil }) == 0
	mut dummy_x := u16(0)
	mut dummy_y := u16(0)
	// In dry_run, a_dev/b_dev are nil so apply_module cleanly returns 0 on matching dims and -1 on mismatched dims.
	assert lstack.apply_module('layers.0.q_proj', voidptr(&dummy_y), voidptr(&dummy_x), 1, 4, 4, unsafe { nil }) == 0
	assert lstack.apply_module('layers.0.q_proj', voidptr(&dummy_y), voidptr(&dummy_x), 1, 8, 4, unsafe { nil }) == -1
	assert lstack.apply_module('layers.0.q_proj', voidptr(&dummy_y), voidptr(&dummy_x), 1, 4, 8, unsafe { nil }) == -1

	// qwen4_ext_dispatch.v: qmmf_use_half_below
	assert dispatch.qmmf_use_half_below(-1) == false
	assert dispatch.qmmf_use_half_below(0) == false
	assert dispatch.qmmf_use_half_below(1) == true
	assert dispatch.qmmf_use_half_below(599) == true
	assert dispatch.qmmf_use_half_below(600) == false
	assert dispatch.qmmf_use_half_below(601) == false
}

fn C.es_unix_listen(path &char) int

fn C.es_unix_connect(path &char) int

fn C.es_unix_accept(listen_fd int) int

fn test_parallel_preload_and_weight_keeper() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_wk_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic('mkdir failed: ${err}') }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	shard_path := os.join_path(tmp_dir, 'model-00001-of-00001.safetensors')
	// Build a shard with: embed_tokens (skippable), a BF16 tensor (0x3F80 = 1.0), and a large F16 tensor (>4096 B to test even-byte splitting).
	mut embed_raw := []u8{len: 512, init: u8(0x22)}
	mut bf16_raw := []u8{len: 8}
	// 4 x BF16 1.0 (0x3F80 LE -> 0x80, 0x3F) -> should convert to F16 1.0 (0x3C00 LE -> 0x00, 0x3C)
	for i := 0; i < 4; i++ {
		bf16_raw[i * 2] = 0x80
		bf16_raw[i * 2 + 1] = 0x3F
	}
	mut big_raw := []u8{len: 9000}
	for i := 0; i < big_raw.len; i++ {
		big_raw[i] = u8((i * 7 + 3) & 0xFF)
	}
	preload_cov4_write_safetensors(shard_path, [
		PreloadCov4TensorSpec{
			name:  'model.embed_tokens.weight'
			dtype: 'F16'
			shape: [i64(16), 16]
			data:  embed_raw
		},
		PreloadCov4TensorSpec{
			name:  'model.layers.0.norm.weight'
			dtype: 'BF16'
			shape: [i64(4)]
			data:  bf16_raw
		},
		PreloadCov4TensorSpec{
			name:  'model.layers.0.q_proj.trellis'
			dtype: 'U8'
			shape: [i64(9000)]
			data:  big_raw
		},
	], map[string]string{}) or { panic('write shard failed: ${err}') }
	os.write_file(os.join_path(tmp_dir, 'config.json'), '{"hidden_size":256,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":1024}') or {
		panic('write config.json failed: ${err}')
	}

	manifest := runtime.load_model_manifest(tmp_dir) or { panic('load_model_manifest failed: ${err}') }

	// 1. plan_parallel_shard_preload: skip_embed_tokens=true skips embed_tokens and splits 9000B tensor across <=4096B chunks.
	base := unsafe { voidptr(u64(0x100000)) }
	plan := runtime.plan_parallel_shard_preload(manifest, base, u64(64 * 1024), true, 4096) or {
		panic('plan_parallel_shard_preload failed: ${err}')
	}
	assert plan.tensor_count == 2
	assert 'model.embed_tokens.weight' !in plan.tensor_ptrs
	assert 'model.layers.0.norm.weight' in plan.tensor_ptrs
	assert 'model.layers.0.q_proj.trellis' in plan.tensor_ptrs
	// 256-byte GPU alignment check
	for _, ptr in plan.tensor_ptrs {
		assert (u64(ptr) & 255) == 0
	}
	// 9000B split into 4096 + 4096 + 808 = 3 chunks + 1 chunk for BF16 norm = 4 chunks
	assert plan.chunks.len == 4

	// 2. pack_preload_chunk: verify BF16 -> F16 conversion and raw byte fidelity against the real shard file.
	shard_bytes := os.read_bytes(shard_path) or { panic('read shard failed: ${err}') }
	mut packed_norm := []u8{len: 256}
	runtime.pack_preload_chunk(unsafe { &u8(u64(shard_bytes.data) + plan.chunks[0].file_start) },
		plan.chunks[0], packed_norm.data)
	for i := 0; i < 4; i++ {
		assert packed_norm[i * 2] == 0x00 && packed_norm[i * 2 + 1] == 0x3C
	}
	mut packed_big0 := []u8{len: int(plan.chunks[1].gpu_len)}
	runtime.pack_preload_chunk(unsafe { &u8(u64(shard_bytes.data) + plan.chunks[1].file_start) },
		plan.chunks[1], packed_big0.data)
	assert packed_big0 == big_raw[..4096]

	// 3. allocate_device_arena_with_external_weights + populate_warm_device_ptrs + preload_shards_parallel (dry_run)
	mut alloc := runtime.new_arena_allocator(u64(8 * 1024 * 1024))
	_ = alloc.reserve('weights', u64(64 * 1024)) or { panic(err) }
	_ = alloc.reserve('act_scratch_and_graph_desc', u64(64 * 1024)) or { panic(err) }
	mut arena := runtime.allocate_device_arena_with_external_weights(alloc, u64(0x200000), u64(64 * 1024), u64(7), true) or {
		panic('allocate_device_arena_with_external_weights failed: ${err}')
	}
	defer {
		arena.free()
	}
	assert arena.weights_warm == true
	assert u64(arena.region_ptr('weights') or { unsafe { nil } }) == u64(0x200000)
	mut sl := runtime.new_shard_loader(manifest, &arena, true)
	defer {
		sl.cleanup()
	}
	warm_n := sl.populate_warm_device_ptrs(true) or { panic('populate_warm_device_ptrs failed: ${err}') }
	assert warm_n == 2
	assert sl.loaded_count == 2
	assert 'model.layers.0.q_proj.trellis' in sl.device_ptrs
	sp := cuda.new_stream_pair()
	pre_n := sl.preload_shards_parallel(&sp, true) or { panic('preload_shards_parallel(dry) failed: ${err}') }
	assert pre_n == 0

	// 4. compute_model_weight_fingerprint determinism & sensitivity
	fp_a := runtime.compute_model_weight_fingerprint(manifest, false) or { panic(err) }
	fp_b := runtime.compute_model_weight_fingerprint(manifest, false) or { panic(err) }
	fp_c := runtime.compute_model_weight_fingerprint(manifest, true) or { panic(err) }
	assert fp_a.len == 64 && fp_a == fp_b && fp_a != fp_c

	// 5. Real Unix domain socket SCM_RIGHTS FD passing roundtrip
	sock_path := os.join_path(tmp_dir, 'wk.sock')
	lfd := C.es_unix_listen(sock_path.str)
	assert lfd >= 0
	defer {
		C.close(lfd)
		os.rm(sock_path) or {}
	}
	cfd := C.es_unix_connect(sock_path.str)
	assert cfd >= 0
	defer {
		C.close(cfd)
	}
	sfd := C.es_unix_accept(lfd)
	assert sfd >= 0
	defer {
		C.close(sfd)
	}
	payload_file := os.join_path(tmp_dir, 'fd_payload.txt')
	os.write_file(payload_file, 'weight-keeper-scm-ok') or { panic(err) }
	mut f_send := os.open(payload_file) or { panic(err) }
	defer {
		f_send.close()
	}
	wk_hdr := loader_manifest.encode_scm_rights_header(loader_manifest.WeightKeeperHandle{
		model_fingerprint: fp_a
		vmm_fd:            f_send.fd
		total_bytes:       u64(4096)
		num_tensors:       2
		generation:        1
	})
	runtime.scm_send_fd(sfd, wk_hdr, f_send.fd) or { panic('scm_send_fd failed: ${err}') }
	recv_hdr, recv_fd := runtime.scm_recv_fd(cfd, 128) or { panic('scm_recv_fd failed: ${err}') }
	assert recv_fd >= 0
	defer {
		C.close(recv_fd)
	}
	dec := loader_manifest.decode_scm_rights_header(recv_hdr, recv_fd) or { panic('decode_scm_rights_header failed: ${err}') }
	assert dec.model_fingerprint == fp_a && dec.total_bytes == u64(4096) && dec.num_tensors == 2
	mut rbuf := []u8{len: 20}
	rn := sys.pread(recv_fd, rbuf.data, u64(20), i64(0))
	assert rn == 20 && rbuf.bytestr() == 'weight-keeper-scm-ok'

	// 6. is_fuse_filesystem + error-path coverage for attach/daemon and CUDA VMM shareable FFI in CPU build
	assert !runtime.is_fuse_filesystem('')
	_ = runtime.is_fuse_filesystem(tmp_dir)
	if _ := runtime.try_attach_weight_keeper('', manifest, false) {
		assert false, 'empty sock_path must error'
	}
	if _ := runtime.run_weight_keeper_daemon('', tmp_dir, false) {
		assert false, 'empty sock_path daemon must error'
	}
	if !cuda.is_cuda_enabled() {
		if _ := cuda.vmm_create_physical_shareable(4096, 0) {
			assert false, 'expected vmm_create_physical_shareable to error when CUDA disabled'
		}
		if _ := cuda.vmm_export_posix_fd(1) {
			assert false, 'expected vmm_export_posix_fd to error when CUDA disabled'
		}
		if _ := cuda.vmm_import_posix_fd(1) {
			assert false, 'expected vmm_import_posix_fd to error when CUDA disabled'
		}
	}
}
