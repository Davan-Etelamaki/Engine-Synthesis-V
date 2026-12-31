module main

import cognition.policy as cog_policy
import config
import contracts
import cuda
import diffusion.engine
import draft.control
import json2
import kv.codecs
import kv.core as kv_core
import loader.exlr8
import loader.manifest as loader_manifest
import loader.runtime
import math
import media
import es_cli
import model.adapters
import model.cpu
import model.dflash
import model.embed
import model.qwen4
import model.qwen4.infra
import multimodal
import net
import os
import scheduler.core as sched_core
import scheduler.policy as sched_policy
import server.admin
import server.http as srv_http
import server.image_routes
import server.infra as srv_infra
import server.prompt_assist
import server.security
import storage
import strconv
import sync
import sync.stdatomic
import sys
import sys.telemetry
import time
import tokenizer

// resolve_lean_boot_slot_cap keeps initial boot slot allocation lean
// (requested warm baseline <= 8 unless explicitly requested higher) instead of
// pre-allocating dozens of idle slots upfront; slots scale UP/DOWN on the fly.
fn resolve_lean_boot_slot_cap(requested_batch int, resolved_max int) int {
	if resolved_max <= 0 {
		return if requested_batch > 0 { requested_batch } else { 4 }
	}
	mut base := if requested_batch > 0 { requested_batch } else { 4 }
	if base < 4 {
		base = 4
	}
	if requested_batch <= 8 && base > 8 {
		base = 8
	}
	return if base < resolved_max { base } else { resolved_max }
}

fn try_send_bool(ch chan bool) bool {
	select {
		ch <- true {
			return true
		}
		else {
			return false
		}
	}
	return false
}

fn release_slot(ch chan bool) {
	select {
		_ := <-ch {
		}
		else {
		}
	}
}

fn make_alert_rule(name string, metric string, threshold f64) telemetry.AlertRule {
	return telemetry.AlertRule{ name: name, metric: metric, threshold: threshold, severity: 'warning' }
}

fn listen_tcp_with_fallback(host string, port int) !net.TcpListener {
	if host == '0.0.0.0' || host == '::' || host == '' {
		return net.listen_tcp(.ip6, '[::]:${port}', dualstack: true) or {
			net.listen_tcp(.ip, '0.0.0.0:${port}')!
		}
	}
	if host.contains(':') {
		return net.listen_tcp(.ip6, '[${host}]:${port}', dualstack: true)!
	}
	return net.listen_tcp(.ip, '${host}:${port}')!
}

fn reject_busy_conn(mut conn net.TcpConn, ext_chain &telemetry.RequestExtensionChain, rctx telemetry.RequestContext) {
	write_accept_reject(mut conn, '503 Service Unavailable', '{"error":"server connection limit reached"}', '503')
	ext_chain.run_complete(rctx, 503, 0.0)
}

struct ShutdownAwaitPlan {
	wg_done       chan bool
	watchdog_done chan bool
	owner_done    chan bool
	has_owner     bool
}

fn signal_shutdown_all(mut listener net.TcpListener, conn_jobs chan &TcpConnJob, fast_jobs chan &TcpConnJob, mut handler srv_http.Handler, mut conn_wg sync.WaitGroup, watchdog_stop chan bool, watchdog_done chan bool) ShutdownAwaitPlan {
	listener.close() or { eprintln('[engine-synthesis] warning: listener close failed: ${err}') }
	conn_jobs.close()
	fast_jobs.close()
	if handler.image_st != unsafe { nil } {
		image_routes.request_image_gen_interrupt(mut handler.image_st)
	}
	signaled_conns := handler.shutdown_active_conns()
	stdatomic.store_u64(&handler.rss_watchdog_stopping, 1)
	_ = try_send_bool(watchdog_stop)
	has_owner := handler.owner != unsafe { nil }
	owner_done := chan bool{cap: 1}
	if has_owner {
		mut owner_ptr := handler.owner
		spawn fn [mut owner_ptr, owner_done] () {
			owner_ptr.stop()
			owner_done <- true
		}()
	}
	println('[engine-synthesis] shutdown: active conns signaled (${signaled_conns})')
	wg_done := chan bool{cap: 1}
	spawn fn [mut conn_wg, wg_done] () {
		conn_wg.wait()
		wg_done <- true
	}()
	return ShutdownAwaitPlan{
		wg_done:       wg_done
		watchdog_done: watchdog_done
		owner_done:    owner_done
		has_owner:     has_owner
	}
}

fn abort_shutdown_live_subsystem(msg string) {
	eprintln('[engine-synthesis] warning: ${msg}; skipping unsafe teardown of live resources')
	exit(1)
}

fn await_done(ch chan bool, timeout time.Duration, ok_msg string, warn_msg string) bool {
	select {
		_ := <-ch {
			if ok_msg.len > 0 {
				println(ok_msg)
			}
			return true
		}
		timeout {
			eprintln(warn_msg)
			return false
		}
	}
	return false
}

fn opt_or_env(val string, flag string, env_key string) string {
	if val.len > 0 {
		return val
	}
	return bootstrap_flag_or_env(flag, env_key)
}

fn log_lifecycle(mut lg telemetry.RotatingRequestLogger, id string, path string) {
	if lg.enabled() {
		lg.log_entry(telemetry.RequestLogEntry{
			request_id: id
			method:     'LIFECYCLE'
			path:       path
			status:     200
		}) or { eprintln('[engine-synthesis] warning: ${id} request log failed: ${err}') }
	}
}

fn write_accept_reject(mut conn net.TcpConn, status_line string, body string, tag string) {
	conn.set_write_timeout(2 * time.second)
	n := conn.write_string('HTTP/1.1 ${status_line}\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}') or {
		eprintln('[engine-synthesis] warning: ${tag} write failed: ${err}')
		0
	}
	if n <= 0 {
		eprintln('[engine-synthesis] warning: ${tag} wrote ${n} bytes')
	}
	conn.close() or { eprintln('[engine-synthesis] warning: ${tag} close failed: ${err}') }
}

struct RequestAuditExtension {
mut:
	logger &telemetry.RotatingRequestLogger = unsafe { nil }
}

fn (_ RequestAuditExtension) name() string {
	return 'request_audit'
}

fn (_ RequestAuditExtension) on_request_start(mut ctx telemetry.RequestContext) bool {
	_ = ctx
	return true
}

fn (e RequestAuditExtension) on_request_complete(ctx telemetry.RequestContext, status int, latency_ms f64) {
	mut lg := e.logger
	if lg != unsafe { nil } && lg.enabled() {
		lg.log_entry(telemetry.RequestLogEntry{
			request_id: ctx.request_id
			method:     'TCP'
			path:       ctx.path
			status:     status
			latency_ms: latency_ms
		}) or {
			eprintln('[engine-synthesis] request audit log failed: ${err}')
		}
	}
}

struct ServeBootstrapOptions {
	log_format          string
	log_level           string
	img_enabled         bool
	img_only            bool
	img_audio_ready     bool
	img_models_dir      string
	img_te_dir          string
	img_lora_dir        string
	img_emb_dir         string
	img_cn_dir          string
	img_lora_mb         int
	img_cn_mb           int
	img_vram_mb         int
	allowed_model_roots string
	pa_url              string
	pa_model            string
	pa_key              string
	pa_allow_net        string
	pa_allow_private    bool
}

fn bootstrap_flag_or_env(flag string, env_key string) string {
	args := os.args
	prefix := '${flag}='
	for i := 1; i < args.len; i++ {
		a := args[i]
		if a.starts_with(prefix) {
			return a[prefix.len..].trim_space()
		}
		if a == flag && i + 1 < args.len {
			return args[i + 1].trim_space()
		}
	}
	return os.getenv(env_key).trim_space()
}

fn finalize_stage_profile(tag string, mut prof sys.StageProfiler) {
	summary := prof.summary_json()
	println('[${tag}] profile=${summary}')
	out_path := os.getenv('ESV_PROFILE_OUT').trim_space()
	if out_path.len > 0 {
		line := '{"mode":"${tag}","profile":${summary}}\n'
		flags := sys.o_wronly | sys.o_append | sys.o_creat | sys.o_nofollow | sys.o_cloexec
		fd := sys.open_mode(out_path, flags, u32(0o600))
		if fd < 0 {
			eprintln('[${tag}] warn=profile_open_failed errno=${sys.last_errno()}')
			prof.reset()
			return
		}
		raw := line.bytes()
		mut written := 0
		for written < raw.len {
			n := sys.write(fd, unsafe { voidptr(&raw[written]) }, u64(raw.len - written))
			if n < 0 {
				err_no := sys.last_errno()
				if err_no == sys.eintr {
					continue
				}
				eprintln('[${tag}] warn=profile_write_failed errno=${err_no}')
				break
			}
			if n == 0 {
				eprintln('[${tag}] warn=profile_write_failed errno=0')
				break
			}
			written += int(n)
		}
		if sys.close(fd) != 0 {
			eprintln('[${tag}] warn=profile_close_failed errno=${sys.last_errno()}')
		}
	}
	prof.reset()
}

fn configure_sys_runtime_env() {
	telemetry.configure_nvml_probe(telemetry.NvmlProbeConfig{
		display_env:         os.getenv('DISPLAY')
		wayland_display_env: os.getenv('WAYLAND_DISPLAY')
		disable_nvml:        os.getenv('ESV_DISABLE_NVML').trim_space() == '1'
		enable_nvml:         os.getenv('ESV_ENABLE_NVML').trim_space() == '1'
	})
	telemetry.configure_runtime_dir(telemetry.RuntimeDirConfig{
		xdg_runtime_dir: os.getenv('XDG_RUNTIME_DIR')
	})
	sys.configure_profiler(sys.ProfilerConfig{
		enable_nvtx: os.getenv('ESV_NVTX').trim_space() == '1'
	})
}

fn parse_main_env_bool(name string, default_v bool) !bool {
	raw := os.getenv(name)
	if raw.trim_space().len == 0 {
		return default_v
	}
	return parse_env_bool_checked(raw) or { return error('invalid boolean for ${name}: ${raw}') }
}

fn parse_main_env_int_range(name string, default_v int, min_v int, max_v int) !int {
	raw := os.getenv(name)
	s := raw.trim_space()
	if s.len == 0 {
		return default_v
	}
	n := strconv.atoi(s) or { return error('${name} must be an integer, got: ${raw}') }
	if n < min_v || n > max_v {
		return error('${name} out of range [${min_v}..${max_v}]: ${s}')
	}
	return n
}

fn parse_main_env_f32_pos(name string, default_v f32) !f32 {
	raw := os.getenv(name)
	s := raw.trim_space()
	if s.len == 0 {
		return default_v
	}
	v64 := strconv.atof64(s) or { return error('${name} must be a finite number, got: ${raw}') }
	v := f32(v64)
	if math.is_nan(v) || math.is_inf(v, 0) || v <= 0.0 {
		return error('${name} requires a positive finite value, got: ${raw}')
	}
	return v
}

fn parse_main_clamped_env(key string, def_val int, lo int, hi int) !int {
	raw := os.getenv(key).trim_space()
	if raw == '' {
		return def_val
	}
	v := strconv.atoi(raw) or { return error('invalid integer env ${key}="${raw}": ${err}') }
	return if v < lo {
		lo
	} else if v > hi {
		hi
	} else {
		v
	}
}

fn parse_mtp_hot_blocks_env() int {
	return parse_cpu_env_int('EXL3_MTP_HOT_BLOCKS', 0)
}

fn parse_cpu_env_flag(name string) bool {
	v := os.getenv(name).trim_space().to_lower()
	return v in ['1', 'true', 'yes', 'on']
}

fn parse_cpu_env_int(name string, def int) int {
	raw := os.getenv(name).trim_space()
	if raw.len == 0 {
		return def
	}
	n := raw.int()
	return if n > 0 { n } else { def }
}

fn build_cpu_kv_env_config() cpu.CpuKvEnvConfig {
	return cpu.CpuKvEnvConfig{
		kv_codec:         os.getenv('ES_CPU_KV_CODEC')
		kv_split:         parse_cpu_env_int('ES_CPU_KV_SPLIT', 1)
		loop_passes:      parse_cpu_env_int('ES_CPU_LOOP_PASSES', 1)
		sgf:              parse_cpu_env_flag('ES_CPU_SGF')
		photon:           parse_cpu_env_flag('ES_CPU_PHOTON')
		tsp:              parse_cpu_env_flag('ES_CPU_TSP')
		value_index:      parse_cpu_env_flag('ES_CPU_VALUE_INDEX')
		aqua:             parse_cpu_env_flag('ES_CPU_AQUA')
		milestones:       parse_cpu_env_flag('ES_CPU_GDN_MILESTONES')
		profile:          parse_cpu_env_flag('ES_CPU_LAYER_PROFILE')
		wavefront_budget: parse_cpu_env_flag('ES_CPU_WAVEFRONT_BUDGET')
		sgf_ctrl_factory: codecs.new_ephemeral_sgf_orbital_controller
	}
}

fn build_host_gpu_env_probe() infra.HostGpuEnvProbe {
	return infra.HostGpuEnvProbe{
		vk_icd_filenames: os.getenv('VK_ICD_FILENAMES')
		sycl_home:        os.getenv('SYCL_HOME')
	}
}

fn build_qwen4_env_config(profile_stages bool) !infra.Qwen4EnvConfig {
	prof_env := os.getenv('ESV_PROFILE_STAGES')
	return infra.Qwen4EnvConfig{
		mhc_sinkhorn_iters:     parse_main_env_int_range('ESV_MHC_SINKHORN_ITERS', 0, 0, 256)!
		depth_attnres:          parse_main_env_bool('ESV_DEPTH_ATTNRES', false)!
		depth_attnres_temp:     parse_main_env_f32_pos('ESV_DEPTH_ATTNRES_TEMP', f32(1.0))!
		moe_offload:            parse_main_env_bool('ESV_MOE_OFFLOAD', false)!
		moe_reorder:            parse_main_env_bool('ESV_MOE_REORDER', false)!
		moe_reorder_hot_prefix: parse_main_env_int_range('ESV_MOE_REORDER_HOT_PREFIX', 8, 0, 1024)!
		moe_reorder_min_steps:  parse_main_env_int_range('ESV_MOE_REORDER_MIN_STEPS', 1, 1, 1000)!
		aqua_kv:                parse_main_env_bool('ESV_AQUA_KV', false)!
		sgf_rerope:             parse_main_env_bool('ESV_SGF_REROPE', false)!
		aqua_predictor_path:    os.getenv('ESV_AQUA_PREDICTOR_PATH')
		ple_clock_cache:        parse_main_env_bool('ESV_PLE_CLOCK_CACHE', false)!
		gdn_milestone_slots:    parse_main_env_int_range('ESV_GDN_MILESTONE_UVA_SLOTS', 0, 0, 4096)!
		host_embed_uva:         parse_main_env_bool('ESV_HOST_EMBED_UVA', false)!
		debug_bands:            os.getenv('ESV_DEBUG_BANDS') == '1'
		mtp_hot_blocks:         parse_mtp_hot_blocks_env()
		debug_taps_dir:         os.getenv('ES_DEBUG_TAPS')
		debug_tap_stages:       os.getenv_opt('ES_DEBUG_TAP_STAGES') or { 'all' }
		profile_stages:         profile_stages || prof_env == '1' || prof_env == 'true'
	}
}

fn build_nemochonk_env_config() !infra.NemoChonkEnvConfig {
	return infra.NemoChonkEnvConfig{
		mtp_fp8:                os.getenv('ES_NC_MTP_FP8') != '0'
		mtp_shortlist_disabled: os.getenv('ES_NC_MTP_SHORTLIST') == '0'
		mtp_subvocab_disabled:  os.getenv('ES_NC_MTP_SUBVOCAB') == '0'
		mtp_subvocab_cap:       parse_main_clamped_env('ES_NC_MTP_SUBVOCAB_CAP', 3072, 512, 8192)!
		mtp_ring_enabled:       os.getenv('ES_NC_MTP_SINK_RING') != '0'
		mtp_coprune_enabled:    os.getenv('ES_NC_MTP_COPRUNE') != '0'
		mtp_coprune_k_min:      parse_main_clamped_env('ES_NC_MTP_COPRUNE_KMIN', 4, 1, 16)!
		lmhead_pruned_disabled: os.getenv('ES_NC_LMHEAD_PRUNED') == '0'
		treewy_enabled:         os.getenv('ES_NC_TREEWY') != '0'
		unwrite_enabled:        os.getenv('ES_NC_UNWRITE') != '0'
		prof_enabled:           os.getenv('ESV_NC_STAGE_PROFILE') == '1'
	}
}

fn build_qwen4_exp_from_env(cfg config.RuntimeConfig, manifest loader_manifest.ModelManifest, card_gib f64) !&qwen4.Qwen4ExpModel {
	return qwen4.build_qwen4_exp_with_env(cfg, manifest, card_gib, build_qwen4_env_config(cfg.profile_stages)!, build_nemochonk_env_config()!)
}

fn run_verify_mtp_mode(snap &config.RuntimeConfig) {
	if snap.model_dir.len == 0 {
		eprintln('[engine-synthesis] --verify-mtp requires --model-dir')
		exit(1)
	}
	manifest := runtime.load_model_manifest(snap.model_dir) or {
		eprintln('[engine-synthesis] manifest error: ${err}')
		exit(1)
	}
	vram_gib := probe_vram_gib(snap.model_dir, true)
	mut qm := build_qwen4_exp_from_env(*snap, manifest, vram_gib) or {
		eprintln('[engine-synthesis] model build error: ${err}')
		exit(1)
	}
	defer {
		qm.close()
	}
	qm.init_device_arenas(false) or {
		eprintln('[engine-synthesis] arena init error: ${err}')
		exit(1)
	}
	loaded_mtp_tensors := qm.load_weights(false) or {
		eprintln('[engine-synthesis] weight load error: ${err}')
		exit(1)
	}
	println('[engine-synthesis] verify-mtp loaded ${loaded_mtp_tensors} tensor(s)')
	configure_sys_runtime_env()
	mut prof := sys.new_stage_profiler(snap.profile_stages)
	defer {
		prof.close()
	}
	tok_path := os.join_path(snap.model_dir, 'tokenizer.json')
	tekken_path := os.join_path(snap.model_dir, 'tekken.json')
	mut prompt_ids := []u32{}
	if os.is_file(tok_path) || os.is_file(tekken_path) {
		mut tok := tokenizer.load_bpe_tokenizer(snap.model_dir) or {
			eprintln('[engine-synthesis] tokenizer error: ${err}')
			exit(1)
		}
		sample_prompt := '<|im_start|>user\nExplain how paged KV caches work in GPU LLM inference engines.<|im_end|>\n<|im_start|>assistant\n'
		tok_sw := time.new_stopwatch()
		prof.nvtx.push_range('verify_mtp_tokenize')
		prompt_ids = tok.encode(sample_prompt)
		prof.nvtx.pop_range()
		prof.record_tokenize_sample(sample_prompt.len, prompt_ids.len, f64(tok_sw.elapsed().microseconds()))
	} else {
		prompt_ids = [u32(151644), 872, 198, 791, 6864, 315, 9822, 374, 151645]
	}
	prof.nvtx.push_range('verify_mtp_run')
	qm.run_verify_mtp(prompt_ids) or {
		prof.nvtx.pop_range()
		eprintln('[engine-synthesis] --verify-mtp error: ${err}')
		exit(1)
	}
	prof.nvtx.pop_range()
	finalize_stage_profile('verify-mtp', mut prof)
}

// kld_ref_path_requested treats an absent or whitespace-only --ref value as no
// reference path so the KLD driver never opens an empty/blank filename.
fn kld_ref_path_requested(path string) bool {
	return path.trim_space().len > 0
}

// kld_resolve_eval_ids keeps tokenizer/corpus ids whenever present and only
// falls back to reference ids for an empty eval set with at least two ids.
fn kld_resolve_eval_ids(tokenizer_ids []u32, ref_ids []u32) []u32 {
	if tokenizer_ids.len == 0 && ref_ids.len >= 2 {
		return ref_ids.clone()
	}
	return tokenizer_ids.clone()
}

fn run_kld_mode(snap &config.RuntimeConfig, dry_run bool, kld_corpus_path string, kld_base_out string, kld_ref_path string) {
	if snap.deterministic {
		cuda.set_deterministic_mode(true)
	}
	mut acc := contracts.KldDetailedAccumulator{}
	if snap.model_dir.len == 0 || dry_run || !cuda.is_cuda_enabled() {
		// Deterministic CPU/dry-run KLD self-check when no live GPU model is active.
		synth_logits := [f32(2.0), 0.5, -0.5, -1.0]
		ref_lp := contracts.log_softmax_f64(synth_logits)
		acc.observe_logits_f32(synth_logits, u32(0), ref_lp)
		rep := acc.finalize()
		println('[kld] mode=dry_run tokens=${rep.tokens} nll=${rep.nll:.4f} ppl=${rep.ppl:.4f} delta_ppl=${rep.delta_ppl:.6f} top1=${rep.top1_match:.4f} top5=${rep.top5_match:.4f} kld_mean=${rep.kld_mean:.6f} kld_median=${rep.kld_median:.6f} kld_p95=${rep.kld_p95:.6f} kld_max=${rep.kld_max:.6f} kld_sym=${rep.kld_sym_mean:.6f}')
		return
	}
	manifest := runtime.load_model_manifest(snap.model_dir) or {
		eprintln('[engine-synthesis] --kld manifest error: ${err}')
		exit(1)
	}
	vram_gib := probe_vram_gib(snap.model_dir, true)
	mut qm := build_qwen4_exp_from_env(*snap, manifest, vram_gib) or {
		eprintln('[engine-synthesis] --kld model build error: ${err}')
		exit(1)
	}
	defer {
		qm.close()
	}
	qm.init_device_arenas(false) or {
		eprintln('[engine-synthesis] --kld arena init error: ${err}')
		exit(1)
	}
	loaded_kld_tensors := qm.load_weights(false) or {
		eprintln('[engine-synthesis] --kld weight load error: ${err}')
		exit(1)
	}
	println('[kld] loaded ${loaded_kld_tensors} tensor(s)')
	configure_sys_runtime_env()
	mut kld_prof := sys.new_stage_profiler(snap.profile_stages)
	defer {
		kld_prof.close()
	}
	corpus_text := if kld_corpus_path.len > 0 {
		os.read_file(kld_corpus_path) or {
			eprintln('[engine-synthesis] --kld cannot read --corpus ${kld_corpus_path}: ${err}')
			exit(1)
		}
	} else {
		contracts.default_kld_corpus_text()
	}
	tok_path := os.join_path(snap.model_dir, 'tokenizer.json')
	tekken_path := os.join_path(snap.model_dir, 'tekken.json')
	mut eval_ids := []u32{}
	if os.is_file(tok_path) || os.is_file(tekken_path) {
		if mut tok := tokenizer.load_bpe_tokenizer(snap.model_dir) {
			tok_sw := time.new_stopwatch()
			kld_prof.nvtx.push_range('kld_tokenize')
			enc := tok.encode(corpus_text)
			kld_prof.nvtx.pop_range()
			kld_prof.record_tokenize_sample(corpus_text.len, enc.len, f64(tok_sw.elapsed().microseconds()))
			if enc.len >= 2 {
				eval_ids = enc.clone()
			}
		}
	}
	mut ref_rows := [][]f64{}
	mut ref_vocab := 0
	ref_path := kld_ref_path.trim_space()
	if kld_ref_path_requested(ref_path) {
		ref_ids, rv, rr := sys.read_kld_ref_bin(ref_path) or {
			eprintln('[engine-synthesis] --kld cannot read --ref ${ref_path}: ${err}')
			exit(1)
		}
		ref_vocab = rv
		ref_rows = rr.clone()
		eval_ids = kld_resolve_eval_ids(eval_ids, ref_ids)
	}
	if eval_ids.len < 2 {
		eprintln('[engine-synthesis] --kld requires >= 2 tokens from --corpus or tokenizer.json')
		exit(1)
	}
	vocab_sz := if manifest.cfg.vocab_size > 0 {
		manifest.cfg.vocab_size
	} else {
		151936
	}
	if ref_vocab > 0 && ref_vocab != vocab_sz {
		eprintln('[engine-synthesis] --kld ref vocab mismatch: ref=${ref_vocab} model=${vocab_sz}')
		exit(1)
	}
	mut all_vocab_ids := []u32{len: vocab_sz}
	for vi := 0; vi < vocab_sz; vi++ {
		all_vocab_ids[vi] = u32(vi)
	}
	mut base_rows := [][]f64{}
	if kld_base_out.len > 0 {
		base_rows = [][]f64{cap: eval_ids.len - 1}
	}
	kld_eval_sw := time.new_stopwatch()
	kld_prof.nvtx.push_range('kld_eval')
	for pos := 0; pos + 1 < eval_ids.len; pos++ {
		target := eval_ids[pos + 1]
		res := qm.forward_step(&infra.ForwardBatch{
			token_ids:           [eval_ids[pos]]
			positions:           [i32(pos)]
			seq_lens:            [i32(pos)]
			block_table:         [i32(0)]
			slot_ids:            [i32(0)]
			extra_tokens:        1
			sample_last_n:       1
			is_prefill:          false
			temperature:         0.0
			candidate_token_ids: all_vocab_ids
			want_logprobs:       true
			use_cuda_graph:      false
		}) or {
			eprintln('[engine-synthesis] --kld forward error at pos ${pos}: ${err}')
			exit(1)
		}
		if res.candidate_logits.len != vocab_sz {
			eprintln('[engine-synthesis] --kld expected ${vocab_sz} full-vocab logits at pos ${pos}, got ${res.candidate_logits.len}')
			exit(1)
		}
		if kld_base_out.len > 0 {
			base_rows << contracts.log_softmax_f64(res.candidate_logits)
		}
		ref_lp := if pos < ref_rows.len { ref_rows[pos] } else { []f64{} }
		acc.observe_logits_f32(res.candidate_logits, target, ref_lp)
	}
	kld_prof.nvtx.pop_range()
	kld_prof.record_longctx_sample(eval_ids.len, f64(kld_eval_sw.elapsed().microseconds()), 0.0)
	if kld_base_out.len > 0 {
		sys.write_kld_ref_bin(kld_base_out, eval_ids, vocab_sz, base_rows) or {
			eprintln('[engine-synthesis] --kld failed to write --kld-base ${kld_base_out}: ${err}')
			exit(1)
		}
		println('[kld] wrote reference logprobs (${base_rows.len} rows x ${vocab_sz} vocab) -> ${kld_base_out}')
	}
	rep := acc.finalize()
	println('[kld] tokens=${rep.tokens} nll=${rep.nll:.4f} ppl=${rep.ppl:.4f} ref_ppl=${rep.ref_ppl:.4f} delta_ppl=${rep.delta_ppl:.6f} top1=${rep.top1_match:.4f} top5=${rep.top5_match:.4f} kld_mean=${rep.kld_mean:.6f} kld_median=${rep.kld_median:.6f} kld_p95=${rep.kld_p95:.6f} kld_max=${rep.kld_max:.6f} kld_sym=${rep.kld_sym_mean:.6f}')
	finalize_stage_profile('kld', mut kld_prof)
}

fn bootstrap_bind_host_is_loopback(host string) bool {
	return host.trim_space().to_lower() in ['127.0.0.1', '::1', 'localhost']
}

// Startup security gate: the HTTP auth state is the union of every configured
// credential source, including the effective config-store api_key that
// Handler.active_api_key prefers over opts.api_key.
fn bootstrap_has_configured_auth(cfg_api_key string, opts_api_key string, scoped_auth_configured bool, http_token_hash string, scoped_env string) bool {
	return cfg_api_key.len > 0 || opts_api_key.len > 0 || scoped_auth_configured
		|| http_token_hash.len > 0 || scoped_env.trim_space().len > 0
}

fn bootstrap_refuses_insecure_bind(host string, has_configured_auth bool) bool {
	return !bootstrap_bind_host_is_loopback(host) && !has_configured_auth
}

fn sync_cuda_atomics_from_config(cfg &config.RuntimeConfig) {
	cuda.sync_atomic_knobs(cfg.cuda_atomic_knobs())
}

fn validate_cidr_list_port(csv string) ! {
	_ = security.parse_cidr_list(csv)!
}

fn env_prefill_fp4_disabled() bool {
	s := os.getenv('EXL3_PREFILL_FP4').trim_space().to_lower()
	return s in ['0', 'false', 'no', 'off']
}

fn should_clamp_nemochonk_boot_slots(dry_run bool, is_nemochonk bool, max_batch_size int) bool {
	return !dry_run && is_nemochonk && max_batch_size > 0
}

fn run_serve_mode(mut store config.ConfigStore, mut opts srv_http.ServerOptions, sopt &ServeBootstrapOptions) {
	assert_res_env := os.getenv('ESV_ASSERT_RESOURCE_INVARIANCE').trim_space().to_lower()
	assert_res_on_shutdown := assert_res_env in ['1', 'true', 'yes', 'on']
	mut boot_res_snap := contracts.ResourceSnapshot{}
	mut have_boot_res_snap := false
	if s := contracts.capture_resource_snapshot(false) {
		boot_res_snap = s
		have_boot_res_snap = true
	} else {
		eprintln('[engine-synthesis] warning: boot resource snapshot unavailable: ${err}')
	}
	store.set_cidr_validator(validate_cidr_list_port)
	security.set_safe_policy_file_reader(sys.read_regular_relative_nofollow)
	store.set_apply_hook(sync_cuda_atomics_from_config)
	mut snap := store.snapshot()
	sync_cuda_atomics_from_config(&snap)
	configure_sys_runtime_env()
	config.set_runtime_dirs_env(config.RuntimeDirsEnv{
		xdg_runtime_dir: os.getenv('XDG_RUNTIME_DIR')
		xdg_cache_home:  os.getenv('XDG_CACHE_HOME')
		home:            os.getenv('HOME')
	})
	tts_cfg := multimodal.tts_backend_config_from_vars(
		os.getenv('ESV_TTS_BACKEND'),
		os.getenv('ESV_TTS_MODEL_DIR'),
		os.getenv('ESV_TTS_ESPEAK_BIN'),
		os.getenv('ESV_TTS_RUNTIME'),
		os.getenv('ESV_TTS_DATA_DIR'),
		os.getenv('ESV_TTS_VOICE'),
		os.getenv('ESV_TTS_FFMPEG_BIN'),
	) or {
		eprintln('[engine-synthesis] TTS config error: ${err}')
		exit(2)
	}
	multimodal.set_tts_backend_config(tts_cfg)
	asr_cfg := multimodal.asr_backend_config_from_vars(
		os.getenv('ESV_ASR_BACKEND'),
		os.getenv('ESV_ASR_MODEL'),
		os.getenv('ESV_ASR_BIN'),
		os.getenv('ESV_ASR_LANGUAGE'),
		os.getenv('ESV_ASR_THREADS'),
		os.getenv('ESV_ASR_FFMPEG_BIN'),
	) or {
		eprintln('[engine-synthesis] ASR config error: ${err}')
		exit(2)
	}
	multimodal.set_asr_backend_config(asr_cfg)
	multimodal.set_video_subprocess_env(os.environ())
	sched_policy.set_distributed_auth_config(
		sched_policy.ClusterAuthConfig{
			secret:      os.getenv('ESV_CLUSTER_HMAC_SECRET')
			prev_secret: os.getenv('ESV_CLUSTER_HMAC_PREV_SECRET')
			key_id:      os.getenv('ESV_CLUSTER_HMAC_KEY_ID')
		},
		sched_policy.StageAuthConfig{
			hmac_secret:      os.getenv('ESV_STAGE_HMAC_SECRET')
			prev_hmac_secret: os.getenv('ESV_STAGE_HMAC_PREV_SECRET')
			key_id:           os.getenv('ESV_STAGE_HMAC_KEY_ID')
		},
	)
	runtime.set_gdn_loader_env_options(runtime.GdnLoaderEnvOptions{
		gdn_state_int8:  snap.gdn_state_int8
		deltalog_window: snap.gdn_deltalog_window
	})
	storage.set_cold_tier_key_hex(os.getenv('ES_COLD_TIER_KEY_HEX'))
	cjk_raw := os.getenv('HQ_HEAD_BLOCK')
	cjk_enabled := cog_policy.parse_cjk_head_block_flag(cjk_raw, false)
	cog_policy.set_cjk_head_block_enabled(cjk_enabled)
	cuda.configure_host_ram_guard(snap.host_ram_reserve_mb, snap.host_ram_limit_mb)
	glibc_ok := sys.configure_host_glibc_allocator()
	println('[engine-synthesis] allocator_init: glibc_mallopt_ok=${glibc_ok}')
	hw := cuda.probe_hardware_resources(snap.disk_tier_path)
	guard_denials, guard_inflight, guard_reserve := cuda.host_ram_guard_stats()
	println('[engine-synthesis] hardware_resources: host_ram_avail_mib=${hw.host_ram_available_bytes / (1024 * 1024)} effective_avail_mib=${hw.effective_available_bytes / (1024 * 1024)} allocatable_mib=${hw.allocatable_bytes / (1024 * 1024)} reserve_mib=${guard_reserve / (1024 * 1024)} cgroup_active=${hw.cgroup_active} cgroup_limit_mib=${hw.cgroup_limit_bytes / (1024 * 1024)} gpu_vram_free_mib=${hw.gpu_vram_free_bytes / (1024 * 1024)} bottleneck=${hw.bottleneck} guard_denials=${guard_denials} guard_inflight=${guard_inflight}')
	mut qmodel_ptr := &qwen4.Qwen4ExpModel(unsafe { nil })
	mut is_embed_only := false
	mut manifest_opt := ?loader_manifest.ModelManifest(none)
	if snap.model_dir.len > 0 && !sopt.img_only {
		manifest := runtime.load_model_manifest(snap.model_dir) or {
			eprintln('[engine-synthesis] manifest error: ${err}')
			exit(1)
		}
		is_embed_only = is_embedding_only_model(&manifest.cfg)
		manifest_opt = manifest
	}
	if is_embed_only {
		snap = store.set_startup_sysmem_budgets(0, 0, 0)
	} else {
		total_sysmem_mb := snap.sysmem_kv_mb + snap.sysmem_recurrent_mb + snap.sysmem_multimodal_mb
		if total_sysmem_mb > 0 {
			req_bytes := u64(total_sysmem_mb) * 1024 * 1024
			allowed_bytes := cuda.clamp_host_ram_budget_bytes(req_bytes, 'bootstrap.sysmem_budgets') or {
				eprintln('[engine-synthesis] host RAM guard error: ${err}')
				exit(2)
			}
			new_kv, new_rec, new_mm, clamped := clamp_startup_sysmem_budgets(snap.sysmem_kv_mb,
				snap.sysmem_recurrent_mb, snap.sysmem_multimodal_mb, allowed_bytes)
			if clamped {
				eprintln('[engine-synthesis] warning: clamping startup sysmem budgets (kv=${snap.sysmem_kv_mb}MiB + recurrent=${snap.sysmem_recurrent_mb}MiB + mm=${snap.sysmem_multimodal_mb}MiB = ${total_sysmem_mb}MiB) -> (kv=${new_kv}MiB + recurrent=${new_rec}MiB + mm=${new_mm}MiB) to fit allocatable host RAM (${allowed_bytes / (1024 * 1024)}MiB)')
				snap = store.set_startup_sysmem_budgets(new_kv, new_rec, new_mm)
			}
		}
	}
	if !opts.dry_run && snap.loop_passes > 1 && snap.loop_overlay_path.len > 0
		&& !os.exists(snap.loop_overlay_path) {
		eprintln('[engine-synthesis] loop_overlay_path does not exist: ${snap.loop_overlay_path} (required for loop_passes=${snap.loop_passes})')
		exit(2)
	}
	if snap.model_dir.len > 0 && !sopt.img_only {
		gen_cfg := tokenizer.load_generation_config(snap.model_dir)
		if gen_cfg.eos_token_ids.len > 0 {
			println('[engine-synthesis] generation_config.json eos_token_ids=${gen_cfg.eos_token_ids}')
		}
	}
	mut total_kv_toks := if is_embed_only { i64(0) } else { config.total_context_tokens(snap) }
	mut vram_gib := f64(0.0)
	mut loaded_tensors := 0
	mut loaded_layers := 0
	mut loaded_gdn := 0
	mut loaded_qsa := 0
	srv_infra.configure_structured_log(sopt.log_format, sopt.log_level)
	if manifest := manifest_opt {
		if is_embed_only {
			opts.model = unsafe { nil }
			println('[engine-synthesis] embedding-only model (${manifest.cfg.model_type}); skipping Qwen4/KV GPU arena allocation')
		} else {
			vram_gib = probe_vram_gib(snap.model_dir, !opts.dry_run)
			mut qm := build_qwen4_exp_from_env(snap, manifest, vram_gib) or {
				eprintln('[engine-synthesis] model build error: ${err}')
				exit(1)
			}
			qm.init_device_arenas(opts.dry_run) or {
				eprintln('[engine-synthesis] arena init error: ${err}')
				exit(1)
			}
			// Dynamic bidirectional auto-slots: keep initial boot slot allocation lean
			// (requested warm baseline <= 8 instead of statically pre-allocating 98 idle
			// slots upfront). Active slots scale UP on demand and DOWN on idle/pressure.
			if should_clamp_nemochonk_boot_slots(opts.dry_run, qm.active_arch.family == .nemochonk,
				qm.cfg.max_batch_size) {
				planned_ceil := qm.cfg.max_batch_size
				lean_cap := resolve_lean_boot_slot_cap(snap.max_batch_size, planned_ceil)
				if lean_cap < planned_ceil {
					_ = qm.clamp_nemochonk_boot_slots(lean_cap) or {
						eprintln('[engine-synthesis] dynamic auto-slots boot clamp error: ${err}')
						exit(1)
					}
					println('[engine-synthesis] dynamic auto-slots (boot): lean initial pool ${lean_cap} slots (headroom ceiling ${planned_ceil}, scales up/down on the fly)')
				}
			}
			n_loaded := qm.load_weights(opts.dry_run) or {
				eprintln('[engine-synthesis] weight load error: ${err}')
				exit(1)
			}
			if snap.lora_spec.len > 0 || snap.abl_proj_path.len > 0 {
				ls := adapters.load_lora_stack(snap.lora_spec, snap.abl_proj_path, opts.dry_run) or {
					eprintln('[engine-synthesis] lora/abl_proj load error: ${err}')
					exit(1)
				}
				qm.lora_stack = ls
				println('[engine-synthesis] attached LoRA stack (adapters=${ls.adapters.len}, abl_proj=${ls.abl_proj.active})')
			}
			dflash_dir := if snap.dflash_model_dir.len > 0 {
				snap.dflash_model_dir
			} else {
				snap.draft_model_dir
			}
			if dflash_dir.len > 0 {
				mut df := dflash.load_dflash_drafter(dflash_dir, false) or {
					eprintln('[engine-synthesis] dflash drafter load error: ${err}')
					exit(1)
				}
				if loader_manifest.fitq_manifest_is_fitq(&df.manifest) {
					if target_manifest := manifest_opt {
						if !loader_manifest.fitq_manifest_is_fitq(&target_manifest) {
							eprintln('[engine-synthesis] FITQ drafter requires a FITQ target model')
							exit(1)
						}
						runtime.fitq_validate_drafter_pair(snap.model_dir, dflash_dir) or {
							eprintln('[engine-synthesis] FITQ drafter pairing error: ${err}')
							exit(1)
						}
					} else {
						eprintln('[engine-synthesis] FITQ drafter requires a loaded target model')
						exit(1)
					}
				}
				// EXLR8 releases must pair only with an EXLR8 target; a mixed
				// flat/EXLR8 pair would stage weights in mismatched coordinate
				// bases/quantization and fail closed here instead.
				if exlr8.exlr8_dir_is_release(dflash_dir) {
					if target_manifest := manifest_opt {
						_ = target_manifest
						if !exlr8.exlr8_dir_is_release(snap.model_dir) {
							eprintln('[engine-synthesis] EXLR8 drafter requires an EXLR8 target model')
							exit(1)
						}
						exlr8.exlr8_validate_drafter_pair(snap.model_dir, dflash_dir) or {
							eprintln('[engine-synthesis] EXLR8 drafter pairing error: ${err}')
							exit(1)
						}
					} else {
						eprintln('[engine-synthesis] EXLR8 drafter requires a loaded target model')
						exit(1)
					}
				} else if manifest_opt != none && exlr8.exlr8_dir_is_release(snap.model_dir) {
					eprintln('[engine-synthesis] EXLR8 target model requires an EXLR8 drafter')
					exit(1)
				}
				if os.getenv('ES_DFLASH_MLP_FP8_E4M3') == '1' {
					df.cfg = dflash.DFlashConfig{
						...df.cfg
						mlp_fp8_e4m3: true
					}
				}
				df.load_gpu_weights(opts.dry_run) or {
					eprintln('[engine-synthesis] dflash GPU weight load error: ${err}')
					exit(1)
				}
				qm.dflash = df
				println('[engine-synthesis] attached ${df.cfg.kind} drafter (layers=${df.cfg.num_hidden_layers}, block=${df.cfg.block_size}, gpu=${df.gpu_ready})')
			}
			eff_cjk := snap.cjk_head_block || cog_policy.cjk_head_block_enabled()
			if snap.prefix_wait_ms > 0 || eff_cjk || snap.gdn_state_fp8s_mode > 0 {
				println('[engine-synthesis] runtime options: prefix_wait_ms=${snap.prefix_wait_ms} cjk_head_block=${eff_cjk} gdn_fp8s_mode=${snap.gdn_state_fp8s_mode} fp32_mask=0x${snap.gdn_state_fp32_mask:x}')
			}
			if snap.warmup && !opts.dry_run && cuda.is_cuda_enabled() {
				warm_shapes := run_boot_warmup(mut qm, &snap) or {
					eprintln('[engine-synthesis] ${err}')
					exit(1)
				}
				println('[engine-synthesis] boot warmup OK (${warm_shapes} shapes warmed, graphs=${snap.graph_buckets.len > 0})')
			}
			if qm.cfg.max_batch_size > snap.max_batch_size
				|| (qm.cfg.total_kv_tokens > 0 && qm.cfg.total_kv_tokens < total_kv_toks) {
				eff_max_batch := if qm.cfg.max_batch_size > snap.max_batch_size {
					qm.cfg.max_batch_size
				} else {
					snap.max_batch_size
				}
				if qm.cfg.total_kv_tokens > 0 && qm.cfg.total_kv_tokens < total_kv_toks {
					total_kv_toks = qm.cfg.total_kv_tokens
				}
				eff_max_seq := if total_kv_toks < i64(snap.max_seq_len) {
					int(total_kv_toks)
				} else {
					snap.max_seq_len
				}
				snap = store.reallocate_capacity(eff_max_batch, eff_max_seq, total_kv_toks) or {
					eprintln('[engine-synthesis] failed to reconcile boot capacity (max_batch=${eff_max_batch}, max_seq=${eff_max_seq}, total_kv_tokens=${total_kv_toks}): ${err}')
					exit(1)
				}
			}
			qmodel_ptr = qm
			opts.model = qmodel_ptr
			loaded_tensors = n_loaded
			loaded_layers = qmodel_ptr.layers.len
			loaded_gdn = qmodel_ptr.gdn_layers.len
			loaded_qsa = qmodel_ptr.qsa_layers.len
		}
	}
	num_pages := if is_embed_only {
		1
	} else if snap.model_dir.len > 0 && snap.page_size > 0 {
		int((total_kv_toks + i64(snap.page_size) - 1) / i64(snap.page_size))
	} else {
		1024
	}
	mut pt := kv_core.new_page_table(num_pages, snap.page_size, !is_embed_only && snap.sealkv_enabled,
		!is_embed_only && snap.xpool_reclaim)
	pt.configure_runtime_knobs(snap.kv_codec, snap.dual_stream_dma, snap.kva_split_layer,
		snap.prefill_head_alias, snap.photon_enabled)
	pt.apply_kv_policy_config(snap)
	if !is_embed_only && (snap.kv_resident_tokens > 0 || snap.sysmem_kv_mb > 0) {
		pt.configure_host_kv(snap.kv_resident_tokens, snap.sysmem_kv_mb)
	}
	if !is_embed_only && snap.sysmem_recurrent_mb > 0 {
		pt.configure_host_chats(snap.sysmem_recurrent_mb)
	}
	defer {
		pt.close_pools()
		if qmodel_ptr != unsafe { nil } {
			qmodel_ptr.close()
		}
	}
	sys.ignore_sigpipe()
	os.signal_opt(.int, on_shutdown_signal) or {
		eprintln('[engine-synthesis] warning: failed to register SIGINT handler: ${err}')
	}
	os.signal_opt(.term, on_shutdown_signal) or {
		eprintln('[engine-synthesis] warning: failed to register SIGTERM handler: ${err}')
	}
	mut token_store, cidr_rules, trusted_proxies := validate_and_build_security_opts(&snap)
	http_tok_file := os.getenv('ESV_HTTP_TOKEN_FILE').trim_space()
	if http_tok_file.len > 0 {
		raw_tok_bytes := sys.read_regular_bounded_nofollow(http_tok_file, u64(64 * 1024), 'http_token_file') or {
			eprintln('[engine-synthesis] failed to read HTTP token from ${http_tok_file}: ${err}')
			exit(2)
		}
		loaded_tok := raw_tok_bytes.bytestr().trim_space()
		if loaded_tok.len == 0 {
			eprintln('[engine-synthesis] HTTP token file is empty: ${http_tok_file}')
			exit(2)
		}
		loaded_tok_hash := security.sha256_hex_str(loaded_tok)
		token_store.reload_http_token_from_file(http_tok_file) or {
			eprintln('[engine-synthesis] failed to reload HTTP token from ${http_tok_file}: ${err}')
			exit(2)
		}
		if token_store.http_token_hash != loaded_tok_hash {
			eprintln('[engine-synthesis] HTTP token reload mismatch for ${http_tok_file}')
			exit(2)
		}
		opts.api_key = loaded_tok
		println('[engine-synthesis] loaded HTTP token from file (reloads=${token_store.reload_count})')
	}
	if !opts.scoped_auth.is_configured() {
		opts.scoped_auth = security.new_scoped_api_key_store()
	}
	pair_pin := os.getenv('ESV_LAN_PAIRING_PIN').trim_space()
	if pair_pin.len > 0 {
		init_lan_pairing_from_env(pair_pin, snap.served_name, snap.port)
	}
	mut gpu_health := cuda.new_gpu_health_probe(snap.gpu_health_interval_s,
		snap.stall_sentinel_s, snap.exit_if_gpu_dead, snap.fault_log_path)
	if snap.fault_log_path.len > 0 {
		prior_faults := cuda.read_fault_log(snap.fault_log_path)
		if prior_faults.len > 0 {
			eprintln('[engine-synthesis] warning: ${prior_faults.len} prior GPU fault log entries in ${snap.fault_log_path}')
		}
	}
	mut req_logger := telemetry.new_request_logger(snap.request_log_path,
		i64(snap.request_log_max_mb) * 1024 * 1024, 5)
	opts.token_store = token_store
	opts.cidr_rules = cidr_rules
	opts.trusted_proxies = trusted_proxies
	opts.gpu_health = gpu_health
	opts.req_logger = req_logger
	opts.cjk_head_block_enabled = cjk_enabled
	opts.cjk_head_block_raw = cjk_raw
	opts.set_cjk_head_block_vocab_fn = fn (vocab []string, raw string) {
		dflash.set_cjk_head_block_vocab_cfg(vocab, cog_policy.parse_cjk_head_block_flag(raw, true) || cog_policy.cjk_head_block_enabled())
	}
	opts.set_cjk_head_block_prompt_fn = dflash.set_cjk_head_block_prompt
	opts.load_eg2_fn = fn (model_dir string, pooling_mode string) !contracts.EmbeddingEnginePort {
		eng := embed.load_embedding_gemma2(model_dir)!
		mem_after, trimmed := sys.trigger_host_gc_and_malloc_trim()
		mib := 1024.0 * 1024.0
		eprintln('[embedding_gemma2] load complete tensors=${eng.loaded_tensor_count} gpu_ready=${eng.gpu_ready} cpu_weights_released=${eng.cpu_weights_released} rss_bytes=${mem_after.rss_bytes} gc_heap_after_mb=${f64(mem_after.gc_heap_bytes) / mib:.1f} rss_anon_after_mb=${f64(mem_after.rss_anon_bytes) / mib:.1f} trimmed=${trimmed}')
		eng_ptr := &embed.EmbeddingGemma2Engine{
			...eng
			pooling_mode: if pooling_mode == 'last' { 'last' } else { 'mean' }
		}
		return eng_ptr
	}
	opts.csr_graph_search_fn = run_storage_csr_graph_search
	opts.embed_only = is_embed_only
	mut handler := srv_http.new_handler(mut store, mut pt, opts)
	if qmodel_ptr != unsafe { nil } {
		if qmodel_ptr.active_arch.family == .nemochonk {
			mut qptr := qmodel_ptr
			warm_base := resolve_lean_boot_slot_cap(snap.max_batch_size, snap.max_batch_size)
			vram_res := if snap.vram_reserve_gib > 0.0 {
				u64(snap.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0)
			} else {
				u64(2) * 1024 * 1024 * 1024
			}
			handler.sched.configure_dynamic_slots(sched_core.DynamicSlotConfig{
				enabled:             snap.swarm_dynamic_batch_enabled
				min_slots:           1
				warm_baseline_slots: warm_base
				idle_cooldown_steps: 64
				vram_reserve_bytes:  vram_res
			})
			handler.sched.set_slot_resize_hook(fn [mut qptr] (target_slots int) !int {
				qptr.resize_nemochonk_slots(target_slots)!
				new_max := qptr.nc_engine.max_slots()
				qptr.cfg.max_batch_size = new_max
				return new_max
			}, true)
			handler.sched.set_slot_release_hook(fn [mut qptr] (sid int) {
				qptr.release_nemochonk_slot(sid)
			})
			if handler.draft_windows != unsafe { nil } {
				mut draft_win := handler.draft_windows
				handler.sched.set_aux_slot_resize_hook(fn [mut draft_win] (target_slots int) !int {
					draft_win.ensure_slot_capacity(target_slots)!
					return draft_win.slot_capacity()
				})
			}
		}
		if qmodel_ptr.dflash_ready() || snap.draft_mode == 'dflash' || snap.dflash_model_dir.len > 0 {
			mut qdf := qmodel_ptr
			handler.sched.set_dflash_prime_consumer(fn [mut qdf] (entry control.DFlashPrimeEntry) ! {
				qdf.prime_dflash_slot_from_prefix(entry)!
			})
		}
	}
	handler.refresh_telemetry_snapshot()
	allowed_roots := if sopt.allowed_model_roots.len > 0 {
		sopt.allowed_model_roots
	} else {
		os.getenv('ES_ALLOWED_MODEL_ROOTS').trim_space()
	}
	if allowed_roots.len > 0 {
		media.configure_allowed_model_roots(allowed_roots)
		println('[engine-synthesis] allowed-model-roots configured (${media.allowed_model_roots().len} canonical root(s))')
	}
	mut img_eng_opt := ?engine.DiffusionEngine(none)
	if sopt.img_enabled {
		mut ie := engine.new_diffusion_engine(engine.DiffusionEngineConfig{
			models_dir:             sopt.img_models_dir
			text_encoder_dir:       sopt.img_te_dir
			lora_dir:               sopt.img_lora_dir
			embeddings_dir:         sopt.img_emb_dir
			controlnet_dir:         sopt.img_cn_dir
			vram_budget_bytes:      u64(sopt.img_vram_mb) * 1024 * 1024
			lora_cache_bytes:       u64(sopt.img_lora_mb) * 1024 * 1024
			controlnet_cache_bytes: u64(sopt.img_cn_mb) * 1024 * 1024
			audio_ready:            sopt.img_audio_ready
		})
		mut img_refresh := engine.AssetRefreshReport{}
		if sopt.img_models_dir.len > 0 || sopt.img_lora_dir.len > 0 || sopt.img_emb_dir.len > 0
			|| sopt.img_cn_dir.len > 0 {
			img_refresh = ie.refresh_assets() or {
				eprintln('[engine-synthesis] image asset discovery warning: ${err}')
				engine.AssetRefreshReport{}
			}
		}
		img_eng_opt = ie
		if mut ieref := img_eng_opt {
			image_routes.configure_image_engine_with_opts(mut handler.image_st.image_state, mut ieref, opts.image_opts)
			admin.configure_image_asset_dirs_on(mut handler.image_st.image_state, sopt.img_models_dir,
				sopt.img_lora_dir, sopt.img_emb_dir, sopt.img_cn_dir)
		}
		println('[engine-synthesis] image engine enabled (only=${sopt.img_only}, models_dir=${sopt.img_models_dir}, models=${img_refresh.models_count}, loras=${img_refresh.loras_count}, emb=${img_refresh.embeddings_count}, cn=${img_refresh.controlnets_count}, errors=${img_refresh.errors.len}, lora_cache_mb=${sopt.img_lora_mb}, cn_cache_mb=${sopt.img_cn_mb})')
	}
	defer {
		image_routes.clear_image_engine(mut handler.image_st)
	}
	pa_url := opt_or_env(sopt.pa_url, '--prompt-assist-url', 'ES_PROMPT_ASSIST_URL')
	pa_model := opt_or_env(sopt.pa_model, '--prompt-assist-model', 'ES_PROMPT_ASSIST_MODEL')
	pa_key := opt_or_env(sopt.pa_key, '--prompt-assist-api-key', 'ES_PROMPT_ASSIST_API_KEY')
	if sopt.pa_key.len > 0 {
		eprintln('[engine-synthesis] warning: --prompt-assist-api-key in argv is visible in /proc; prefer ES_PROMPT_ASSIST_API_KEY')
	}
	if pa_key.len > 0 && pa_url.len == 0 {
		eprintln('[engine-synthesis] warning: prompt-assist key set without --prompt-assist-url; disabled')
	}
	mut pa_allow_nets := opt_or_env(sopt.pa_allow_net, '--prompt-assist-allow-net', 'ES_PROMPT_ASSIST_ALLOW_NET')
	allow_private := sopt.pa_allow_private || parse_cpu_env_flag('ES_PROMPT_ASSIST_ALLOW_PRIVATE')
	if allow_private {
		priv_cidrs := prompt_assist.build_private_egress_cidrs()
		pa_allow_nets = if pa_allow_nets.len > 0 {
			'${pa_allow_nets},${priv_cidrs}'
		} else {
			priv_cidrs
		}
	}
	if pa_url.len > 0 || pa_model.len > 0 {
		prompt_assist.configure_prompt_assist_with_state(mut handler.image_st.prompt_assist_st, pa_url, pa_model, pa_key, pa_allow_nets) or {
			eprintln('[engine-synthesis] prompt-assist config error: ${err}')
			exit(2)
		}
		if pa_url.len > 0 {
			println('[engine-synthesis] prompt-assist enabled (model=${pa_model}, allow_private=${allow_private}, allow_nets_set=${pa_allow_nets.len > 0})')
		}
	}
	mut disk_tier_summary := 'disk=off'
	if snap.disk_tier_path.len > 0 && (snap.disk_cache_mb > 0 || snap.disk_tier_limit_gb > 0) {
		vol_probe := storage.probe_volume(snap.disk_tier_path)
		mut lock_ok := false
		if handler.pt.disk_tier != unsafe { nil } {
			handler.pt.disk_tier.set_o_direct(vol_probe.o_direct_supported)
			lock_ok = handler.pt.disk_tier.try_acquire_process_lock() or {
				eprintln('[engine-synthesis] DiskTier lock warning: ${err}')
				false
			}
		}
		disk_tier_summary = 'disk=${snap.disk_tier_path}(o_direct=${vol_probe.o_direct_supported},qd=${vol_probe.recommended_queue_depth},lock=${lock_ok},${vol_probe.read_bw_mb_s:.0f}MB/s)'
	}
	mut handler_ptr := &handler
	handler_ptr.ensure_callbacks_bound()
	has_auth := bootstrap_has_configured_auth(snap.api_key, opts.api_key,
		handler.security_st.scoped_auth.is_configured(), token_store.http_token_hash, '')
	if bootstrap_refuses_insecure_bind(opts.host, has_auth) {
		eprintln('[engine-synthesis] security error: refusing non-loopback bind (${opts.host}) without auth (configure --api-key/ESV_API_KEY, ESV_HTTP_TOKEN_FILE, or ESV_SCOPED_API_KEYS, or bind to 127.0.0.1/::1/localhost)')
		exit(2)
	}
	bind_addr := '${opts.host}:${snap.port}'
	mut listener := listen_tcp_with_fallback(opts.host, snap.port) or {
		eprintln('[engine-synthesis] server listen error: ${err}')
		exit(1)
	}
	listener.set_accept_timeout(250 * time.millisecond)
	tcp_pool_max := resolve_tcp_worker_pool_size()
	conn_sem := chan bool{cap: tcp_pool_max}
	conn_jobs := chan &TcpConnJob{cap: tcp_pool_max}
	fast_sem := chan bool{cap: tcp_fast_lane_pool_size}
	fast_jobs := chan &TcpConnJob{cap: tcp_fast_lane_pool_size}
	mut conn_wg := sync.new_waitgroup()
	mut main_spawned := u64(if tcp_pool_max < 32 { tcp_pool_max } else { 32 })
	mut fast_spawned := u64(4)
	mut keep_awake := es_cli.KeepAwakeGuard{}
	keep_awake.acquire('serving')
	defer {
		keep_awake.release()
	}
	base_ext := telemetry.new_request_extension_chain()
	mut ext_chain := &telemetry.RequestExtensionChain{
		extensions: base_ext.extensions.clone()
	}
	ext_chain.register(RequestAuditExtension{ logger: req_logger })
	for _ in 0 .. int(main_spawned) {
		spawn run_tcp_conn_worker(mut handler_ptr, conn_jobs, conn_sem, mut conn_wg)
	}
	for _ in 0 .. int(fast_spawned) {
		spawn run_tcp_conn_worker(mut handler_ptr, fast_jobs, fast_sem, mut conn_wg)
	}
	mut lifeline := es_cli.new_lifeline_watchdog(snap.lifeline_ppid)
	ui_manifest := es_cli.render_playground_manifest(es_cli.UiBundleConfig{
		locale:       snap.ui_locale
		served_model: snap.served_name
	})
	log_lifecycle(mut req_logger, 'boot', '/boot')
	model_summary := if loaded_tensors > 0 {
		'${loaded_tensors} tensors (${loaded_layers} layers, gdn=${loaded_gdn}, qsa=${loaded_qsa})'
	} else if is_embed_only {
		'embedding-only'
	} else {
		'synthetic/unloaded'
	}
	prefix_tiers_summary := if is_embed_only {
		'off'
	} else {
		'ram=${snap.sysmem_kv_mb}MiB, rec=${snap.sysmem_recurrent_mb}MiB, ${disk_tier_summary}'
	}
	// /metrics requires dedicated metrics_token when configured, or inherits api/scoped auth otherwise.
	metrics_auth := if token_store.metrics_token_hash.len > 0 {
		'token'
	} else if has_auth {
		'inherited'
	} else {
		'false'
	}
	println('[engine-synthesis] Ready\n  Listen   : http://${bind_addr} (served=${snap.served_name}, auth=${has_auth}, metrics_auth=${metrics_auth}, cidrs=${cidr_rules.len}, otlp=${snap.otlp_endpoint.len > 0}, chunked_sse=true, ui_manifest=${ui_manifest.len}B, log=${sopt.log_format}/${sopt.log_level})\n  Model    : ${model_summary}')
	if is_embed_only {
		println('  VRAM     : ${vram_gib:.1f} GiB (embedding-only)\n  Capacity : pooling=${snap.pooling_mode}, kv_cache=off, demo_tiny=${snap.demo_tiny}\n  Accel    : draft=off, graphs=0, prefix_tiers=[${prefix_tiers_summary}]')
	} else {
		println('  VRAM     : ${vram_gib:.1f} GiB (cache_mode=${opts.cache_mode}, kv_codec=${snap.kv_codec}, kv_pages=${num_pages})\n  Capacity : batch=${snap.max_batch_size}, max_seq=${snap.max_seq_len}, total_kv=${total_kv_toks}, profile=${snap.prefill_profile}, demo_tiny=${snap.demo_tiny}\n  Accel    : draft=${snap.draft_mode}(k=${snap.draft_tokens}), graphs=${snap.graph_buckets.len}, prefix_tiers=[${prefix_tiers_summary}]')
	}
	mut hub := telemetry.new_telemetry_hub(64, [
		make_alert_rule('vram_high', 'vram_pct', 95.0),
		make_alert_rule('gpu_temp_high', 'gpu_temp_c', 88.0),
	])
	mut nvml_probe := telemetry.NvmlProbe{}
	nvml_ready := nvml_probe.init(0)
	defer {
		nvml_probe.close()
	}
	boot_sw := time.new_stopwatch()
	mut deny_limiter := security.new_login_rate_limiter(120, 60)
	mut gh_interval := snap.gpu_health_interval_s
	mut gh_stall := snap.stall_sentinel_s
	mut gh_exit := snap.exit_if_gpu_dead
	mut loop_cfg_epoch := snap.epoch
	mut stall_fatal_exit := false
	watchdog_stop := chan bool{cap: 1}
	watchdog_done := chan bool{cap: 1}
	spawn handler_ptr.start_host_rss_watchdog_loop(watchdog_stop, watchdog_done)
	handler.sched.stage_prof.nvtx.push_range('serve_loop')
	for !shutdown_requested() {
		if store.current_epoch() != loop_cfg_epoch {
			loop_cfg := store.snapshot()
			loop_cfg_epoch = loop_cfg.epoch
			if loop_cfg.gpu_health_interval_s != gh_interval || loop_cfg.stall_sentinel_s != gh_stall
				|| loop_cfg.exit_if_gpu_dead != gh_exit {
				gh_interval = loop_cfg.gpu_health_interval_s
				gh_stall = loop_cfg.stall_sentinel_s
				gh_exit = loop_cfg.exit_if_gpu_dead
				// Preserve live gpu_health pointer shared with workers and handler.metrics.
				gpu_health.update_config(gh_interval, gh_stall, gh_exit)
				eprintln('[engine-synthesis] info: gpu_health config updated (interval_s=${gh_interval}, stall_s=${gh_stall}, exit_dead=${gh_exit}); live probe pointer preserved')
			}
		}
		keep_running, stall_fatal := check_serve_watchdogs(mut gpu_health, mut lifeline,
			snap.lifeline_ppid)
		if !keep_running {
			stall_fatal_exit = stall_fatal
			break
		}
		mut conn := listener.accept() or {
			if err.code() == net.err_timed_out_code {
				should_log, elapsed_s, active_reqs := gpu_health.check_stall_should_log()
				if should_log {
					eprintln('[engine-synthesis] warning: GPU health probe detected request stall elapsed_s=${elapsed_s:.1f} active_requests=${active_reqs}')
				}
				continue
			}
			if shutdown_requested() {
				break
			}
			eprintln('[engine-synthesis] accept() failed: ${err}')
			continue
		}
		peer_ip := conn.peer_ip() or {
			eprintln('[engine-synthesis] warning: peer_ip() failed: ${err}')
			''
		}
		live_cidrs := handler.live_cidr_rules()
		if live_cidrs.len > 0 && !security.cidr_allows_ip(live_cidrs, peer_ip) {
			if !deny_limiter.allow_attempt(peer_ip, time.now().unix()) {
				eprintln('[engine-synthesis] warning: repeated CIDR-denied attempts from ${peer_ip}')
			}
			write_accept_reject(mut conn, '403 Forbidden', '{"error":"client IP not allowed"}', '403')
			continue
		}
		mut rctx := telemetry.RequestContext{
			request_id: '${time.now().unix_nano()}'
			path:       '/tcp'
			model:      snap.served_name
		}
		if !ext_chain.run_start(mut rctx) {
			write_accept_reject(mut conn, '${rctx.reject_status} Forbidden', '{"error":${json2.encode(rctx.reject_reason)}}', 'reject')
			continue
		}
		mut admitted := try_send_bool(conn_sem)
		mut use_fast := false
		if !admitted && is_fast_lane_peek_request(conn.handle) {
			admitted = try_send_bool(fast_sem)
			use_fast = admitted
		}
		if !admitted {
			reject_busy_conn(mut conn, ext_chain, rctx)
			continue
		}
		conn_wg.add(1)
		job := &TcpConnJob{
			conn:      conn
			rctx:      rctx
			ext_chain: ext_chain
			start_ns:  time.sys_mono_now()
		}
		t_jobs := if use_fast { fast_jobs } else { conn_jobs }
		t_sem := if use_fast { fast_sem } else { conn_sem }
		t_max := if use_fast { tcp_fast_lane_pool_size } else { tcp_pool_max }
		mut t_spawned := if use_fast { &fast_spawned } else { &main_spawned }
		select {
			t_jobs <- job {
				if t_sem.len > int(stdatomic.load_u64(t_spawned)) {
					maybe_grow_tcp_workers(mut handler_ptr, t_jobs, t_sem, mut conn_wg, t_spawned, t_max)
				}
			}
			else {
				release_slot(t_sem)
				conn_wg.done()
				reject_busy_conn(mut conn, ext_chain, rctx)
			}
		}
	}
	handler.sched.stage_prof.nvtx.pop_range()
	println('[engine-synthesis] shutdown signal received; draining and closing resources')
	plan := signal_shutdown_all(mut listener, conn_jobs, fast_jobs, mut handler, mut conn_wg,
		watchdog_stop, watchdog_done)
	if !await_done(plan.wg_done, 6 * time.second, '[engine-synthesis] shutdown: conn_wg drained', '[engine-synthesis] warning: conn_wg drain timed out after 6s') {
		abort_shutdown_live_subsystem('connection workers still live; persist_long_lived_on_shutdown skipped to avoid racing live workers')
	}
	if !await_done(plan.watchdog_done, 5 * time.second, '', '[engine-synthesis] warning: watchdog shutdown timed out after 5s') {
		abort_shutdown_live_subsystem('RSS watchdog still live; persist_long_lived_on_shutdown skipped to avoid racing watchdog')
	}
	if plan.has_owner && !await_done(plan.owner_done, 12 * time.second, '[engine-synthesis] shutdown: owner stopped', '[engine-synthesis] warning: owner stop timed out after 12s') {
		abort_shutdown_live_subsystem('owner loop still live; persist_long_lived_on_shutdown skipped to avoid racing owner loop')
	}
	handler.owner = unsafe { nil }
	handler.close_resources()
	println('[engine-synthesis] shutdown: resources closed')
	persisted_ll := handler.sched.persist_long_lived_on_shutdown(2)
	if handler.spill_vault != unsafe { nil } {
		handler.spill_vault.close()
	}
	flushed_ram := handler.pt.flush_ram_to_disk()
	flushed_unload := if handler.pt.disk_tier != unsafe { nil } {
		handler.pt.disk_tier.flush_on_unload()
	} else {
		0
	}
	if persisted_ll > 0 || flushed_ram > 0 || flushed_unload > 0 {
		println('[engine-synthesis] shutdown: flushed long_lived=${persisted_ll} ram_pages=${flushed_ram} disk_entries=${flushed_unload}')
	}
	recent_faults := handler.sched.recovery.recent_faults(5)
	if recent_faults.len > 0 {
		eprintln('[engine-synthesis] shutdown: ${recent_faults.len} recent recovery fault(s):')
		for rf in recent_faults {
			eprintln('  - job=${rf.job_id} stage=${rf.stage} action=${rf.action}: ${rf.message}')
		}
	}
	println('[engine-synthesis] shutdown: stage_profiler=${handler.sched.stage_prof.summary_json()}')
	handler.sched.stage_prof.reset()
	handler.sched.stage_prof.close()
	if handler.pt.disk_tier != unsafe { nil } {
		handler.pt.disk_tier.release_process_lock()
		handler.pt.disk_tier.close_all()
	}
	if handler.sched.store != unsafe { nil } {
		handler.sched.store.close()
	}
	uptime_s := u64(boot_sw.elapsed().seconds())
	log_lifecycle(mut req_logger, 'shutdown', '/shutdown')
	handler.metrics.mu.@lock()
	run_prompt_tokens := handler.metrics.prompt_tokens_total
	run_completion_tokens := handler.metrics.completion_tokens_total
	run_requests := handler.metrics.requests_total
	handler.metrics.mu.unlock()
	gpu_snap := gpu_health.snapshot()
	nvml_sample := if nvml_ready { nvml_probe.sample() } else { telemetry.NvmlSample{} }
	vram_pct := if gpu_snap.last_total_bytes > 0 {
		f64(gpu_snap.last_total_bytes - gpu_snap.last_free_bytes) * 100.0 / f64(gpu_snap.last_total_bytes)
	} else {
		0.0
	}
	avg_tps := if uptime_s > 0 { f64(run_completion_tokens) / f64(uptime_s) } else { 0.0 }
	shutdown_cfg := store.snapshot()
	fired_alerts := hub.ingest(telemetry.NodeTelemetrySample{
		node_id:     shutdown_cfg.served_name
		ts_unix:     time.now().unix()
		tps:         avg_tps
		vram_pct:    vram_pct
		gpu_temp_c:  nvml_sample.temp_c
		power_watts: nvml_sample.power_w
		active_reqs: gpu_snap.active_requests
	})
	for al in fired_alerts {
		eprintln('[engine-synthesis] alert=${al.rule_name} node=${al.node_id} metric=${al.metric} value=${al.value:.2f} threshold=${al.threshold:.2f}')
	}
	replayed := hub.replay_node(shutdown_cfg.served_name, 0)
	if replayed.len > 0 {
		println('[engine-synthesis] shutdown: telemetry_hub samples=${replayed.len} alerts=${fired_alerts.len}')
	}
	if shutdown_cfg.otlp_endpoint.len > 0 {
		exported_otlp := handler.export_otlp_recent_requests(shutdown_cfg.otlp_endpoint) or {
			eprintln('[engine-synthesis] warning: OTLP export failed: ${err}')
			0
		}
		if exported_otlp > 0 {
			println('[engine-synthesis] shutdown: exported ${exported_otlp} OTLP span(s) to ${shutdown_cfg.otlp_endpoint}')
		}
	}
	if nvml_sample.available && nvml_sample.power_w > 0.0 && avg_tps > 0.0 {
		eff := telemetry.compute_power_efficiency(telemetry.PowerSample{
			nvml_gpu_watts: nvml_sample.power_w
		}, avg_tps)
		println('[engine-synthesis] shutdown: power_eff watts=${eff.total_watts:.1f} j_per_tok=${eff.joules_per_tok:.4f} tok_per_w=${eff.tok_per_watt:.2f}')
	}
	if shutdown_cfg.usage_json_path.len > 0 {
		prev_usage := if os.is_file(shutdown_cfg.usage_json_path) {
			telemetry.load_usage_json(shutdown_cfg.usage_json_path) or {
				eprintln('[engine-synthesis] warning: usage ledger load failed: ${err}')
				telemetry.UsageLedger{}
			}
		} else {
			telemetry.UsageLedger{}
		}
		usage_out := telemetry.UsageLedger{
			prompt_tokens:     prev_usage.prompt_tokens + run_prompt_tokens
			completion_tokens: prev_usage.completion_tokens + run_completion_tokens
			cached_tokens:     prev_usage.cached_tokens
			requests:          prev_usage.requests + run_requests
			uptime_s:          prev_usage.uptime_s + uptime_s
		}
		telemetry.persist_usage_json(shutdown_cfg.usage_json_path, usage_out) or {
			eprintln('[engine-synthesis] warning: usage ledger persist failed: ${err}')
		}
	}
	if shutdown_cfg.ledger_path.len > 0 {
		es_cli.append_ledger_jsonl(shutdown_cfg.ledger_path, es_cli.LedgerEntry{
			run_id:  'shutdown'
			commit:  'runtime'
			regime:  shutdown_cfg.prefill_profile
			metric:  'uptime_s'
			value:   f64(uptime_s)
			passed:  !stall_fatal_exit
			ts_unix: time.now().unix()
		}) or {
			eprintln('[engine-synthesis] warning: ledger append failed: ${err}')
		}
	}
	if shutdown_cfg.drop_cache_on_exit && shutdown_cfg.model_dir.len > 0 {
		drop_rep := telemetry.drop_model_dir_page_cache(shutdown_cfg.model_dir)
		println('[engine-synthesis] dropped OS page cache on exit: files=${drop_rep.files_dropped} bytes=${drop_rep.bytes_dropped} errors=${drop_rep.errors}')
	}
	if handler.sched != unsafe { nil } {
		handler.sched.gdn_milestones.free_slabs()
		cleared_chats, freed_chat_bytes := handler.sched.host_chats.clear_for_pressure()
		if cleared_chats > 0 {
			println('[engine-synthesis] shutdown: cleared ${cleared_chats} host_chats entries (${freed_chat_bytes}B)')
		}
	}
	check_serve_shutdown_resources(have_boot_res_snap, boot_res_snap, assert_res_on_shutdown)
	println('[engine-synthesis] shutdown: done')
	if stall_fatal_exit {
		exit(87)
	}
}
