module main

import config
import cuda
import draft.store as draft_store
import es_cli
import loader.exlr8
import loader.fitq
import loader.manifest as loader_manifest
import loader.ple as loader_ple
import loader.runtime
import math
import model.adapters
import model.qwen4
import model.qwen4.infra
import net
import os
import planner
import server.http as srv_http
import server.infra as srv_infra
import server.security
import strconv
import sync
import sys
import sys.telemetry
import time
import tokenizer
fn sync_cache_mode_checked(mut cfg config.RuntimeConfig, mut opts srv_http.ServerOptions, raw_mode string) ! {
	config.validate_startup_kv_codec(raw_mode)!
	low := raw_mode.trim_space().to_lower()
	cfg.kv_codec = low
	opts.cache_mode = low.to_upper()
}

fn sync_cache_mode(mut cfg config.RuntimeConfig, mut opts srv_http.ServerOptions, raw_mode string) {
	sync_cache_mode_checked(mut cfg, mut opts, raw_mode) or {
		eprintln('[engine-synthesis] invalid cache mode: ${err}')
		exit(2)
	}
}

fn infer_gpu_bw_gbs(caps &telemetry.HostCapabilities) f64 {
	lower := caps.gpu_name.to_lower()
	if lower.contains('b200') || lower.contains('b100') {
		return 8000.0
	}
	if lower.contains('h200') {
		return 4800.0
	}
	if lower.contains('h100') {
		return 3350.0
	}
	if lower.contains('rtx pro 6000') || (lower.contains('blackwell') && lower.contains('6000')) {
		return 1792.0
	}
	if lower.contains('5090') {
		return 1792.0
	}
	if lower.contains('5080') {
		return 960.0
	}
	if lower.contains('4090') {
		return 1008.0
	}
	if lower.contains('4080') {
		return 716.8
	}
	if lower.contains('l40') || lower.contains('6000 ada') {
		return 864.0
	}
	if lower.contains(' l4') || lower.ends_with('l4') {
		return 300.0
	}
	if lower.contains('a100') {
		if lower.contains('40gb') || lower.contains('40g') {
			return 1555.0
		}
		return 2039.0
	}
	if lower.contains('a6000') {
		return 768.0
	}
	if lower.contains('3090') {
		return 936.0
	}
	if lower.contains('orin') || lower.contains('tegra') {
		return 204.8
	}
	return match caps.compute_cap {
		'12.0' { 1792.0 }
		'10.0' { 8000.0 }
		'9.0' { 3350.0 }
		'8.9' { 1008.0 }
		'8.7' { 204.8 }
		'8.6' { 936.0 }
		'8.0' { 2039.0 }
		else { 1008.0 }
	}
}

fn parse_env_bool_checked(val string) !bool {
	v := val.trim_space().to_lower()
	if v in ['1', 'true', 'yes', 'on'] {
		return true
	}
	if v in ['0', 'false', 'no', 'off'] {
		return false
	}
	return error('invalid boolean environment override value: ${val}')
}

fn parse_env_bool(val string) bool {
	return parse_env_bool_checked(val) or {
		eprintln('[engine-synthesis] ${err}')
		exit(2)
	}
}

fn parse_env_int_min(name string, val string, min_v int) int {
	n := strconv.atoi(val.trim_space()) or {
		eprintln('[engine-synthesis] invalid integer for ${name}: ${val}')
		exit(2)
	}
	if n < min_v {
		eprintln('[engine-synthesis] ${name} must be >= ${min_v}, got ${n}')
		exit(2)
	}
	return n
}

fn parse_env_i64_min(name string, val string, min_v i64) i64 {
	n := strconv.parse_int(val.trim_space(), 10, 64) or {
		eprintln('[engine-synthesis] invalid integer for ${name}: ${val}')
		exit(2)
	}
	if n < min_v {
		eprintln('[engine-synthesis] ${name} must be >= ${min_v}, got ${n}')
		exit(2)
	}
	return n
}

fn parse_env_f64_finite(name string, val string) f64 {
	f := strconv.atof64(val.trim_space()) or {
		eprintln('[engine-synthesis] invalid float for ${name}: ${val}')
		exit(2)
	}
	if math.is_nan(f) || math.is_inf(f, 0) {
		eprintln('[engine-synthesis] ${name} must be finite, got ${val}')
		exit(2)
	}
	return f
}

fn check_serve_watchdogs(mut gpu_health cuda.GpuHealthProbe, mut lifeline es_cli.LifelineWatchdog, lifeline_ppid int) bool {
	_ = gpu_health.tick_if_due(time.now().unix_nano())
	if gpu_health.should_exit_on_dead() {
		gpu_health.exit_if_gpu_dead(86)
	}
	if lifeline_ppid > 1 && !lifeline.check_parent_alive(os.getppid()) {
		eprintln('[engine-synthesis] parent lifeline lost (ppid=${lifeline_ppid}); exiting')
		return false
	}
	return true
}

fn serve_tcp_conn_bounded_wg(mut h srv_http.Handler, mut conn net.TcpConn, sem chan bool, mut wg sync.WaitGroup) {
	defer {
		_ = <-sem
		wg.done()
	}
	srv_infra.serve_tcp_conn(mut h.infra_st, mut conn)
}
fn apply_security_env_overrides(mut store security.HotTokenStore, api_rot_csv string, write_keys_csv string, read_keys_csv string, sock_family_raw string) ! {
	rot_trimmed := api_rot_csv.trim_space()
	if rot_trimmed.len > 0 {
		mut rot_tokens := []string{}
		for item in rot_trimmed.split(',') {
			rot_tokens << item.trim_space()
		}
		store.rotate_http_tokens(rot_tokens)!
	}
	for entry in [
		[write_keys_csv, 'ESV_ADMIN_WRITE_KEYS', '1'],
		[read_keys_csv, 'ESV_ADMIN_READ_KEYS', '0'],
	] {
		csv := entry[0].trim_space()
		if csv.len == 0 {
			continue
		}
		writable := entry[2] == '1'
		for raw in csv.split(',') {
			item := raw.trim_space()
			eq := item.index('=') or {
				return error('${entry[1]} entry must be name=key')
			}
			store.register_named_admin_key(item[..eq], item[eq + 1..], writable)!
		}
	}
	security.validate_socket_family_allowed(sys.af_inet)!
	security.validate_socket_family_allowed(sys.af_inet6)!
	fam_raw := sock_family_raw.trim_space()
	if fam_raw.len > 0 {
		fam := strconv.atoi(fam_raw) or {
			return error('invalid ESV_SOCKET_FAMILY integer: ${fam_raw}')
		}
		security.validate_socket_family_allowed(fam)!
	}
}
fn validate_and_build_security_opts(snap &config.RuntimeConfig) (security.HotTokenStore, []security.CidrRule, []security.CidrRule) {
	if snap.tls_cert_path.len > 0 || snap.tls_key_path.len > 0 {
		eprintln('[engine-synthesis] TLS config error: --tls-cert/--tls-key are not supported on the plain TCP HTTP listener (terminate TLS at a reverse proxy)')
		exit(2)
	}
	security.validate_tls_config(security.TlsConfig{
		cert_path: snap.tls_cert_path
		key_path:  snap.tls_key_path
	}) or {
		eprintln('[engine-synthesis] TLS config error: ${err}')
		exit(2)
	}
	mut token_store := security.new_hot_token_store(snap.api_key, snap.metrics_token)
	apply_security_env_overrides(mut token_store, os.getenv('ESV_API_KEY_ROTATION'), os.getenv('ESV_ADMIN_WRITE_KEYS'),
		os.getenv('ESV_ADMIN_READ_KEYS'), os.getenv('ESV_SOCKET_FAMILY')) or {
		eprintln('[engine-synthesis] security config error: ${err}')
		exit(2)
	}
	cidr_rules := security.parse_cidr_list(snap.allowed_cidrs) or {
		eprintln('[engine-synthesis] --allowed-cidrs error: ${err}')
		exit(2)
	}
	trusted_proxies := security.parse_cidr_list(os.getenv('ESV_TRUSTED_PROXIES')) or {
		eprintln('[engine-synthesis] ESV_TRUSTED_PROXIES error: ${err}')
		exit(2)
	}
	return token_store, cidr_rules, trusted_proxies
}

fn env_first(keys []string) ?string {
	for i := 0; i < keys.len; i++ {
		v := os.getenv_opt(keys[i]) or { continue }
		if v.len > 0 {
			return v
		}
	}
	return none
}

// Env precedence: for each setting the FIRST non-empty value in its list wins.
// Engine-specific EXL3_-prefixed aliases are listed first, so they override the
// generic/legacy names (MODEL_PATH, QWEN_EXL3_PORT/PORT, HOST, MAX_SEQ_LEN/
// CONTEXT_SIZE, MAX_BATCH_SIZE) when both are set; legacy names keep working
// unchanged whenever no EXL3_* alias is present. Five settings are aliased:
// EXL3_MODEL_PATH, EXL3_PORT, EXL3_HOST, EXL3_MAX_SEQ, EXL3_MAX_BATCH_SIZE,
// plus the newly wired EXL3_PAGE_SIZE (validated in config.validate_config —
// only 256 boots, other powers of two fail loudly with rc=2).
fn apply_env_overrides(mut cfg config.RuntimeConfig, mut opts srv_http.ServerOptions) {
	config.set_runtime_dirs_env(config.RuntimeDirsEnv{
		xdg_runtime_dir: os.getenv('XDG_RUNTIME_DIR')
		xdg_cache_home:  os.getenv('XDG_CACHE_HOME')
		home:            os.getenv('HOME')
	})
	runtime.set_gdn_loader_env_options(runtime.GdnLoaderEnvOptions{
		gdn_state_int8:  if v := os.getenv_opt('EXL3_GDN_STATE_INT8') {
			v.trim_space().to_lower() in ['1', 'true']
		} else {
			false
		}
		deltalog_window: if v := os.getenv_opt('EXL3_GDN_DELTALOG_WINDOW') {
			if v.trim_space().len > 0 { v.trim_space().int() } else { 16 }
		} else {
			16
		}
	})
	if v := env_first(['ESV_MODEL_PATH', 'EXL3_MODEL_PATH', 'MODEL_PATH', 'EXL3_MODEL_DIR']) {
		cfg.model_dir = v
	}
	if v := env_first(['ESV_SERVED_NAME', 'EXL3_SERVED_NAME']) {
		cfg.served_name = v
	}
	if v := env_first(['ESV_PORT', 'EXL3_PORT', 'QWEN_EXL3_PORT', 'PORT']) {
		p := parse_env_int_min('ESV_PORT', v, 1)
		if p > 65535 {
			eprintln('[engine-synthesis] ESV_PORT must be in 1..65535, got ${p}')
			exit(2)
		}
		cfg.port = p
	}
	if v := env_first(['ESV_HOST', 'EXL3_HOST', 'HOST']) {
		opts.host = v
	}
	if v := env_first(['ESV_API_KEY', 'EXL3_API_KEY', 'API_KEY']) {
		cfg.api_key = v
		opts.api_key = v
	}
	// The HTTP listener is plaintext and expects TLS termination at a reverse
	// proxy. Set ESV_ADMIN_COOKIE_SECURE=1 when the admin UI is reached through
	// an HTTPS proxy so esv_session is minted with the `Secure` attribute; the
	// default (false) keeps the plaintext-LAN admin session working.
	if v := env_first(['ESV_ADMIN_COOKIE_SECURE']) {
		opts.cookie_secure = parse_env_bool(v)
	}
	if v := env_first(['ESV_MAX_BATCH_SIZE', 'EXL3_MAX_BATCH_SIZE', 'QWEN_EXL3_MAX_RUNNING',
		'QWEN_EXL3_CONTEXTS', 'MAX_BATCH_SIZE']) {
		n := parse_env_int_min('ESV_MAX_BATCH_SIZE', v, 1)
		cfg.max_batch_size = n
		cfg.contexts = n
	}
	if v := env_first(['ESV_MAX_SEQ', 'EXL3_MAX_SEQ', 'QWEN_EXL3_CONTEXT_SIZE', 'MAX_SEQ_LEN',
		'CONTEXT_SIZE']) {
		cfg.max_seq_len = parse_env_int_min('ESV_MAX_SEQ', v, 1)
	}
	if v := env_first(['EXL3_TOTAL_KV_TOKENS']) {
		cfg.total_kv_tokens = parse_env_i64_min('EXL3_TOTAL_KV_TOKENS', v, 0)
	}
	if v := env_first(['ESV_VRAM_RESERVE_GIB', 'EXL3_VRAM_RESERVE_GIB', 'QWEN_EXL3_RESERVE_GIB']) {
		cfg.vram_reserve_gib = parse_env_f64_finite('ESV_VRAM_RESERVE_GIB', v)
	}
	if v := env_first(['ESV_CHUNK_SIZE', 'EXL3_CHUNK_SIZE', 'QWEN_EXL3_CHUNK_SIZE']) {
		n := parse_env_int_min('ESV_CHUNK_SIZE', v, 1)
		cfg.chunk_size = n
		if cfg.shared_chunk_size > n {
			cfg.shared_chunk_size = n
		}
	}
	if v := env_first(['EXL3_SYSMEM_KV_MB', 'QWEN_EXL3_SYSMEM_KV_MB']) {
		cfg.sysmem_kv_mb = parse_env_int_min('EXL3_SYSMEM_KV_MB', v, 0)
	}
	if v := env_first(['EXL3_SYSMEM_RECURRENT_MB', 'QWEN_EXL3_SYSMEM_RECURRENT_MB']) {
		cfg.sysmem_recurrent_mb = parse_env_int_min('EXL3_SYSMEM_RECURRENT_MB', v, 0)
	}
	if v := env_first(['EXL3_SYSMEM_MM_MB', 'QWEN_EXL3_SYSMEM_MM_MB']) {
		cfg.sysmem_multimodal_mb = parse_env_int_min('EXL3_SYSMEM_MM_MB', v, 0)
	}
	if v := env_first(['ESV_HOST_RAM_RESERVE_MB']) {
		cfg.host_ram_reserve_mb = parse_env_int_min('ESV_HOST_RAM_RESERVE_MB', v, 0)
	}
	if v := env_first(['ESV_HOST_RAM_LIMIT_MB']) {
		cfg.host_ram_limit_mb = parse_env_int_min('ESV_HOST_RAM_LIMIT_MB', v, 0)
	}
	if v := env_first(['EXL3_RECURRENT_PP', 'QWEN_EXL3_RECURRENT_PP']) {
		cfg.recurrent_checkpoint_interval_pp = parse_env_int_min('EXL3_RECURRENT_PP', v, 0)
	}
	if v := env_first(['EXL3_DISK_CACHE_MB', 'QWEN_EXL3_DISK_CACHE_MB']) {
		n := parse_env_int_min('EXL3_DISK_CACHE_MB', v, 0)
		cfg.disk_cache_mb = n
		cfg.disk_tier_limit_gb = (n + 1023) / 1024
	}
	if v := env_first(['EXL3_PAGE_SIZE']) {
		cfg.page_size = parse_env_int_min('EXL3_PAGE_SIZE', v, 1)
	}
	if v := env_first(['EXL3_NVFP4_ONLINE']) {
		on := parse_env_bool(v)
		cfg.kv_codec = if on { 'nvfp4' } else { 'fp16' }
		opts.cache_mode = if on { 'NVFP4' } else { 'FP16' }
	}
	if v := env_first(['QWEN_EXL3_CACHE_MODE', 'CACHE_MODE']) {
		sync_cache_mode(mut cfg, mut opts, v)
	}
	if v := env_first(['EXL3_HC_INT8']) {
		cfg.hc_int8 = parse_env_bool(v)
	}
	if v := env_first(['EXL3_HC_INT4', 'ESV_HC_INT4']) {
		cfg.hc_int4 = parse_env_bool(v)
	}
	if v := env_first(['EXL3_GDN_STATE_F16']) {
		cfg.gdn_state_f16 = parse_env_bool(v)
	}
	if v := env_first(['EXL3_QSA_SPARSE']) {
		cfg.qsa_sparse_enabled = parse_env_bool(v)
	}
	if v := env_first(['EXL3_SEALKV']) {
		cfg.sealkv_enabled = parse_env_bool(v)
	}
	if v := env_first(['EXL3_GDN_STAGED']) {
		cfg.gdn_staged = parse_env_bool(v)
	}
	if v := env_first(['EXL3_XPOOL_RECLAIM']) {
		cfg.xpool_reclaim = parse_env_bool(v)
	}
	if v := env_first(['EXL3_COW_SNAPSHOTS']) {
		cfg.cow_snapshots = parse_env_bool(v)
	}
	if v := env_first(['EXL3_DUAL_STREAM_DMA']) {
		cfg.dual_stream_dma = parse_env_bool(v)
	}
	if v := env_first(['EXL3_PLE_HOT_ROWS']) {
		low := v.trim_space().to_lower()
		if low in ['0', 'false', 'off'] {
			cfg.ple_hot_rows = 0
		} else if low !in ['1', 'true', 'on'] {
			cfg.ple_hot_rows = parse_env_int_min('EXL3_PLE_HOT_ROWS', v, 0)
		}
	}
	if v := env_first(['EXL3_PLE_MARKOV_PREFETCH']) {
		cfg.ple_markov_pref = parse_env_bool(v)
	}
	if v := env_first(['EXL3_GRAPH_BUCKETS']) {
		low := v.trim_space().to_lower()
		if low in ['0', 'false', 'off', 'no'] {
			cfg.graph_buckets = []int{} // empty set = graphs disabled (see validate_config)
		} else if low !in ['1', 'true', 'on'] {
			parsed := config.parse_buckets(v) or {
				eprintln('[engine-synthesis] invalid EXL3_GRAPH_BUCKETS: ${err}')
				exit(2)
			}
			cfg.graph_buckets = parsed
		}
	}
	if v := env_first(['EXL3_MOE_CONF_TOPK']) {
		cfg.moe_conf_topk = parse_env_bool(v)
	}
	if v := env_first(['EXL3_MOE_CONF_THRESH']) {
		cfg.moe_conf_thresh = f32(parse_env_f64_finite('EXL3_MOE_CONF_THRESH', v))
	}
	if v := env_first(['EXL3_DRAFT_TOKENS', 'QWEN_EXL3_DRAFT_TOKENS']) {
		n := parse_env_int_min('EXL3_DRAFT_TOKENS', v, 0)
		cfg.draft_tokens = n
		cfg.mtp_draft_tokens = n
	}
	if v := env_first(['EXL3_HYBRID_TOKENS', 'QWEN_EXL3_HYBRID_TOKENS']) {
		cfg.hybrid_tokens = parse_env_int_min('EXL3_HYBRID_TOKENS', v, 0)
	}
	if v := env_first(['QWEN_EXL3_NGRAM_MATCH']) {
		cfg.min_gs_draft_len = parse_env_int_min('QWEN_EXL3_NGRAM_MATCH', v, 1)
	}
	if v := env_first(['QWEN_EXL3_DYNAMIC_DRAFT']) {
		cfg.spec_adapt_k = parse_env_bool(v)
	}
	if v := env_first(['QWEN_EXL3_NGRAM_RAM']) {
		cfg.ngram_ram = parse_env_bool(v)
	}
	if v := env_first(['QWEN_EXL3_VISION']) {
		cfg.vision_enabled = parse_env_bool(v)
	}
	if v := env_first(['QWEN_EXL3_ENABLE_THINKING']) {
		low := v.trim_space().to_lower()
		cfg.default_enable_thinking = match low {
			'0', 'false', 'off', 'no' { 'false' }
			'1', 'true', 'on', 'yes' { 'true' }
			'auto' { 'auto' }
			else {
				eprintln('[engine-synthesis] invalid QWEN_EXL3_ENABLE_THINKING: ${v} (expected auto|true|false)')
				exit(2)
			}
		}
	}
	if v := env_first(['QWEN_EXL3_DEBUG_TEMPLATES']) {
		dbg := parse_env_bool(v)
		cfg.log_prompt = dbg
		cfg.log_chat_requests = dbg
	}
	if v := env_first(['EXL3_REPLAY_GATE']) {
		cfg.replay_gate_rounds = if parse_env_bool(v) { 1 } else { 0 }
	}
	if v := env_first(['EXL3_REPLAY_MAX_TOKENS', 'REPLAY_MAX']) {
		cfg.replay_max_tokens = parse_env_int_min('EXL3_REPLAY_MAX_TOKENS', v, 1)
	}
	if v := env_first(['EXL3_REPLAY_RELAX_VETO']) {
		cfg.replay_relax_veto = parse_env_bool(v)
	}
	if v := env_first(['EXL3_REPLAY_SKIP_MTP']) {
		cfg.replay_skip_mtp = parse_env_bool(v)
	}
	if v := env_first(['EXL3_REPLAY_BATCH_CAP']) {
		cfg.replay_batch_cap = parse_env_bool(v)
	}
	if v := env_first(['EXL3_REPLAY_RAMP_CAP']) {
		cfg.replay_ramp_cap = parse_env_bool(v)
	}
	if v := env_first(['EXL3_LOOPED_QWEN']) {
		if parse_env_bool(v) {
			p := if pv := env_first(['EXL3_LOOPED_QWEN_PASSES']) {
				parse_env_int_min('EXL3_LOOPED_QWEN_PASSES', pv, 1)
			} else {
				0
			}
			cfg.loop_passes = if p > 1 { p } else { 2 }
		} else {
			cfg.loop_passes = 1
		}
	} else if v := env_first(['EXL3_LOOPED_QWEN_PASSES']) {
		cfg.loop_passes = parse_env_int_min('EXL3_LOOPED_QWEN_PASSES', v, 1)
	}
	if v := env_first(['EXL3_LOOPED_QWEN_OVERLAY']) {
		cfg.loop_overlay_path = v
	}
	if v := env_first(['GS_STORE']) {
		cfg.gs_mmap_path = v
	}
	if v := env_first(['GS_MMAP']) {
		if v.contains('/') {
			cfg.gs_mmap_path = v
			cfg.gs_mmap_enabled = true
		} else {
			enabled := parse_env_bool(v)
			cfg.gs_mmap_enabled = enabled
			if !enabled {
				cfg.gs_mmap_path = ''
			}
		}
	}
	if v := env_first(['GS_MTP_RIDE']) {
		cfg.gs_mtp_ride = parse_env_bool(v)
	}
	if v := env_first(['GS_UNION']) {
		cfg.gs_union = parse_env_bool(v)
	}
	if v := env_first(['EXL3_DISK_TIER_PATH', 'QWEN_EXL3_DISK_CACHE_DIR']) {
		cfg.disk_tier_path = v
	}
	if v := env_first(['ESV_WEIGHT_KEEPER_SOCK']) {
		cfg.weight_keeper_sock = v.trim_space()
	}
	if v := env_first(['GS_ENABLE']) {
		if !parse_env_bool(v) {
			cfg.gs_mmap_enabled = false
			cfg.gs_mmap_path = ''
		}
	}
	mut has_draft_mode_override := false
	if v := env_first(['EXL3_DRAFT_MODE', 'QWEN_EXL3_DRAFT_MODE']) {
		low := v.trim_space().to_lower()
		if low in ['mtp', 'hybrid', 'dflash', 'ngram', 'off'] {
			cfg.draft_mode = low
			has_draft_mode_override = true
		} else if low == 'disabled' {
			cfg.draft_mode = 'off'
			has_draft_mode_override = true
		} else {
			eprintln('[engine-synthesis] invalid EXL3_DRAFT_MODE: ${v}')
			exit(2)
		}
	}
	if !has_draft_mode_override {
		if v := env_first(['QWEN_EXL3_MTP']) {
			if !parse_env_bool(v) {
				cfg.draft_mode = if cfg.gs_mmap_enabled { 'ngram' } else { 'off' }
			}
		}
	}
	if v := env_first(['DRY_RUN']) {
		if parse_env_bool(v) {
			opts.dry_run = true
		}
	}
	if v := env_first(['EXL3_LOOPCD_OMEGA']) {
		cfg.loopcd_omega = f32(parse_env_f64_finite('EXL3_LOOPCD_OMEGA', v))
	}
	if v := env_first(['EXL3_LOOPCD_REF']) {
		cfg.loopcd_ref = parse_env_int_min('EXL3_LOOPCD_REF', v, 0)
	}
	if v := env_first(['EXL3_ANSWER_TEMP']) {
		cfg.answer_temp = f32(parse_env_f64_finite('EXL3_ANSWER_TEMP', v))
	}
	if v := env_first(['EXL3_KVA_SPLIT_LAYER']) {
		cfg.kva_split_layer = parse_env_int_min('EXL3_KVA_SPLIT_LAYER', v, -1)
	}
	if v := env_first(['EXL3_LORA']) {
		cfg.lora_spec = v
	}
	if v := env_first(['EXL3_ABL_PROJ']) {
		cfg.abl_proj_path = v
	}
	if v := env_first(['EXL3_DRAFT_MODEL_DIR']) {
		cfg.draft_model_dir = v
	}
	if v := env_first(['EXL3_KV_RESIDENT']) {
		cfg.kv_resident_tokens = parse_env_int_min('EXL3_KV_RESIDENT', v, 0)
	}
	if v := env_first(['EXL3_EMBED_HOST']) {
		cfg.embed_host = parse_env_bool(v)
	}
	if v := env_first(['EXL3_PREFILL_HEAD_ALIAS']) {
		cfg.prefill_head_alias = parse_env_bool(v)
	}
	if v := env_first(['ESV_KV_CODEC', 'EXL3_KV_CODEC']) {
		low := v.trim_space().to_lower()
		config.validate_startup_kv_codec(low) or {
			eprintln('[engine-synthesis] invalid ESV_KV_CODEC: ${err}')
			exit(2)
		}
		cfg.kv_codec = low
	}
	if v := env_first(['ESV_POWER_MODE', 'EXL3_POWER_MODE']) {
		low := v.trim_space().to_lower()
		if low in ['full', 'auto', 'eco'] {
			cfg.power_mode = low
		} else {
			eprintln('[engine-synthesis] invalid ESV_POWER_MODE: ${v} (expected full|auto|eco)')
			exit(2)
		}
	}
	if v := env_first(['ESV_DETERMINISTIC', 'EXL3_DETERMINISTIC']) {
		cfg.deterministic = parse_env_bool(v)
	}
	if v := env_first(['ESV_PREFILL_YIELD_CHUNKS', 'EXL3_PREFILL_YIELD_CHUNKS']) {
		cfg.prefill_yield_chunks = parse_env_int_min('ESV_PREFILL_YIELD_CHUNKS', v, 0)
	}
	if v := env_first(['ESV_WARMUP', 'EXL3_WARMUP']) {
		cfg.warmup = parse_env_bool(v)
	}
	if v := env_first(['ESV_PREFILL_PROFILE']) {
		config.apply_prefill_profile(mut cfg, v) or {
			eprintln('[engine-synthesis] invalid ESV_PREFILL_PROFILE: ${err}')
			exit(2)
		}
	}
	if v := env_first(['EXL3_PREFILL_FP4']) {
		if v.trim_space().to_lower() in ['0', 'false', 'no', 'off'] {
			cfg.prefill_nvfp4_enabled = false
		}
	}
	if v := env_first(['ESV_DEMO_TINY']) {
		if parse_env_bool(v) {
			config.apply_demo_tiny_defaults(mut cfg)
		}
	}
	if v := env_first(['ESV_REQUEST_LOG']) {
		cfg.request_log_path = v
	}
	if v := env_first(['ESV_REQUEST_LOG_MAX_MB']) {
		cfg.request_log_max_mb = parse_env_int_min('ESV_REQUEST_LOG_MAX_MB', v, 1)
	}
	if v := env_first(['ESV_DROP_CACHE_ON_EXIT']) {
		cfg.drop_cache_on_exit = parse_env_bool(v)
	}
	if v := env_first(['ESV_GPU_HEALTH_INTERVAL_S']) {
		cfg.gpu_health_interval_s = parse_env_int_min('ESV_GPU_HEALTH_INTERVAL_S', v, 1)
	}
	if v := env_first(['ESV_STALL_SENTINEL_S', 'VLLM_ENGINE_STALL_SENTINEL_S']) {
		cfg.stall_sentinel_s = parse_env_int_min('ESV_STALL_SENTINEL_S', v, 0)
	}
	if v := env_first(['ESV_EXIT_IF_GPU_DEAD']) {
		cfg.exit_if_gpu_dead = parse_env_bool(v)
	}
	if v := env_first(['ESV_FAULT_LOG']) {
		cfg.fault_log_path = v
	}
	if v := env_first(['ESV_CLUSTER_HOSTS']) {
		cfg.cluster_hosts = v.trim_space()
	}
}

fn print_help() {
	println('engine-synthesis — Bare-metal V-lang + CUDA inference engine')
	println('Usage: engine-synthesis [MODE] [OPTIONS]')
	println('Modes:')
	println('  --serve            Start OpenAI-compatible HTTP server (default)')
	println('  --plan             Print CPU-only VRAM & roofline plan')
	println('  --bottlenecks      Run hardware-agnostic bottleneck & complexity proof engine')
	println('  --dump-hw-spec P   Probe CUDA driver and write HardwareSpec JSON to P')
	println('  --hw-spec P        Load offline HardwareSpec JSON from P')
	println('  --reconcile P      Reconcile model against speculative benchmark JSON')
	println('  --w5-bench P       Reconcile model against baseline benchmark JSON')
	println('  --counterfactual C Apply counterfactual (all_ideal, 9b, 9c, moe_native_mxfp4_tc, ...)')
	println('  --cuobjdump-file P Parse cuobjdump --dump-resource-usage report from P')
	println('  --microbench-json P Calibrated microbench floors JSON path')
	println('  --mem-bw-gbs F     Override peak memory bandwidth in GB/s')
	println('  --device N         CUDA device index for live hardware probe (default: 0)')
	println('  --json             Emit structured JSON output for --bottlenecks')
	println('  --inspect          Inspect safetensors manifest, GGUF/split-GGUF, .espack header, FITQ header/tensors, EXLR8 release manifest/tensors, PLE pread, POSIX mmap store')
	println('  --trace-layers     Trace Qwen4Exp layer specs and arena offsets')
	println('  --conformance      Moved to standalone es-conformance (run make conformance)')
	println('  --verify-mtp       Run fast GPU MTP stage probe and 12-hypothesis acceptance check')
	println('  --kld              Run KLD / NLL / perplexity evaluation on --model-dir')
	println('  --json-canon P     Emit canonical key-sorted JSON from P')
	println('  --json-diff A B    Report structural JSON differences between A and B')
	println('  --replay-smoke P N T Validate JSONL smoke trace P against N iterations and termination T')
	println('  --verify-release-rev P N PIN CAND Verify monotonic release revision and pinned publisher key')
	println('  --validate-telemetry P Validate /v1/telemetry JSON payload P against closed schema')
	println('Options:')
	println('  --model-dir PATH   Model directory containing config.json / tokenizer.json')
	println('  --served-name NAME Served model id (default: engine-synthesis)')
	println('  --pooling MODE     Embedding pooling mode: mean or last (default: mean)')
	println('  --host ADDR        Bind address (default: 0.0.0.0)')
	println('  --port PORT        HTTP listen port (default: 8888)')
	println('  --api-key KEY      Optional Bearer token for HTTP API auth')
	println('  --max-batch-size N Max concurrent batch size (default: 6)')
	println('  --max-seq-len N    Max sequence length (default: 393216)')
	println('  --total-kv-tokens N Total KV token budget across dynamic contexts (0 = batch*seq)')
	println('  --vram-reserve-gib N Free VRAM headroom in GiB for dynamic auto-slots (0 = auto)')
	println('  --cache-mode MODE  KV cache mode (NVFP4, FP16, etc.)')
	println('  --chunk-size N     Prefill chunk size (64..393216)')
	println('  --sysmem-kv-mb N   Host RAM KV spill pool in MiB (0..2097152)')
	println('  --sysmem-recurrent-mb N Host RAM recurrent state pool in MiB (0..524288)')
	println('  --host-ram-reserve-mb N Host RAM safety headroom in MiB (default: 2048)')
	println('  --host-ram-limit-mb N   Optional hard host RAM cap in MiB (0 = auto)')
	println('  --recurrent-checkpoint-interval-pp N Recurrent checkpoint interval in tokens (0..262144)')
	println('  --disk-tier-path PATH Disk KV cache directory')
	println('  --disk-cache-mb N  Disk KV cache capacity in MiB (0..16777216)')
	println('  --draft-mode MODE  Speculative draft mode: mtp, ngram, or off')
	println('  --draft-tokens N   MTP draft token count (0..32)')
	println('  --hybrid-tokens N  Hybrid draft token cap (1..64)')
	println('  --replay-max-tokens N Max replay tokens (1..4096)')
	println('  --gs-store PATH    Global suffix mmap store path')
	println('  --ngram-ram BOOL   Preload PLE n-gram table into RAM via MADV_WILLNEED (true/false/1/0)')
	println('  --enable-thinking MODE Default thinking mode: auto, true, or false')
	println('  --debug-templates BOOL Log rendered prompts and chat requests (true/false/1/0)')
	println('  --loop-overlay PATH Optional recurrent loop overlay path')
	println('  --warmup [BOOL]    Run startup warmup pass (default: true; --no-warmup disables)')
	println('  --no-warmup        Disable startup warmup pass')
	println('  --vision BOOL      Enable vision tower (true/false/1/0)')
	println('  --loop-passes N    Recurrent loop pass count (T=1/T=2+)')
	println('  --loopcd-omega F   LoopCD extrapolation weight (0.0..2.0, default: 0.0)')
	println('  --loopcd-ref N     LoopCD reference pass index (0..4, default: 0)')
	println('  --answer-temp F    Answer-phase temperature override (-1.0 = inherit)')
	println('  --kva-split-layer N KVA split layer (-1 = disabled)')
	println('  --lora SPEC        LoRA adapter spec(s) path[:scale],...')
	println('  --abl-proj PATH    Ablation projection sidecar safetensors path')
	println('  --draft-model-dir PATH External DFlash2/DFly2 drafter model directory')
	println('  --dflash-model-dir PATH External DFlash2/DFly2 drafter model directory (alias)')
	println('  --gdn-state-fp32-mask M Bitmask of GDN layers kept in FP32 when FP8S state is active')
	println('  --gdn-state-fp8s-mode N GDN FP8-scaled SSM state mode (0=off, 1=fp8s, 2=hybrid)')
	println('  --prefix-wait-ms N     Shared-prefix batch coalescing wait budget in ms (0..5000)')
	println('  --cjk-head-block       Block spurious CJK head tokens during non-CJK decode')
	println('  --kv-resident N    Resident KV token floor (0..393216)')
	println('  --embed-host [BOOL] Keep embedding table on host RAM')
	println('  --prefill-head-alias [BOOL] Alias prefill LM-head staging buffer')
	println('  --kv-codec CODEC   KV cache codec (nvfp4|fp16)')
	println('  --power-mode MODE  Adaptive ECU power mode (full|auto|eco)')
	println('  --deterministic [BOOL] Enable deterministic CUDA execution mode')
	println('  --prefill-yield-chunks N Yield prefill every N chunks (0..64)')
	println('  --prefill-profile PROF Prefill preset: balanced, low_latency, throughput, or eco')
	println('  --demo-tiny        Synthetic tiny smoke mode (no model weights required)')
	println('  --request-log PATH Rotating JSONL request telemetry log path')
	println('  --request-log-max-mb N Max request log file size in MiB before rotation (default: 64)')
	println('  --log-format MODE  Structured log format: auto, text, or json (default: auto)')
	println('  --log-level LEVEL  Structured log level: error, warn, info, or debug (default: info)')
	println('  --drop-cache-on-exit [BOOL] Drop model-shard OS page cache via posix_fadvise on exit')
	println('  --gpu-health-interval N GPU health probe interval in seconds (default: 5)')
	println('  --stall-sentinel-s N Engine stall sentinel timeout in seconds (0 = disabled, default: 120)')
	println('  --exit-if-gpu-dead [BOOL] Fail-fast exit on sticky CUDA device fault (default: true)')
	println('  --fault-log PATH   Persistent JSONL GPU fault & watchdog event log path')
	println('  --set KEY=VAL      Generic runtime knob override (repeatable)')
	println('  --dry-run          Resolve config + env + plan without starting server')
}

struct WarmupShape {
	rows       int
	is_prefill bool
}

fn plan_warmup_shapes(graph_buckets []int, draft_tokens int, max_batch int) []WarmupShape {
	mut shapes := []WarmupShape{}
	// Post-load MoE + attention warm-up prefill (16 tokens)
	shapes << WarmupShape{
		rows:       16
		is_prefill: true
	}
	// Always warm single-row decode and draft+1 verify width
	mut seen := map[int]bool{}
	eff_batch := if max_batch > 0 { max_batch } else { 1 }
	max_rows := eff_batch * (1 + if draft_tokens > 0 { draft_tokens } else { 0 })
	cap_rows := if max_rows > 64 {
		64
	} else if max_rows < 1 {
		1
	} else {
		max_rows
	}
	for r in [1, 1 + if draft_tokens > 0 { draft_tokens } else { 0 }] {
		if r >= 1 && r <= cap_rows && r !in seen {
			seen[r] = true
			shapes << WarmupShape{
				rows:       r
				is_prefill: false
			}
		}
	}
	for i := 0; i < graph_buckets.len; i++ {
		b := graph_buckets[i]
		if b >= 1 && b <= cap_rows && b !in seen {
			seen[b] = true
			shapes << WarmupShape{
				rows:       b
				is_prefill: false
			}
		}
	}
	return shapes
}

fn run_warmup_bsz1_check(mut qm &qwen4.Qwen4ExpModel, stride int, is_prefill bool, label string) !infra.ForwardResult {
	qm.reset_slot_state(0)
	mut tids := []u32{len: stride}
	mut poss := []i32{len: stride}
	for k := 0; k < stride; k++ {
		tids[k] = u32(1 + (k & 1))
		poss[k] = i32(k)
	}
	res := qm.forward_step(&infra.ForwardBatch{
		token_ids:      tids
		positions:      poss
		seq_lens:       [i32(0)]
		block_table:    [i32(0)]
		slot_ids:       [i32(0)]
		extra_tokens:   stride
		sample_last_n:  1
		is_prefill:     is_prefill
		temperature:    0.0
		want_logprobs:  true
		use_cuda_graph: false
	}) or {
		return error('boot warmup ${label} (bsz=1 stride=${stride} prefill=${is_prefill}) failed: ${err}')
	}
	if res.next_tokens.len == 0 {
		return error('boot warmup ${label} (bsz=1 stride=${stride}) returned empty next_tokens')
	}
	if res.logprobs.len == 0 {
		return error('boot warmup ${label} (bsz=1 stride=${stride}) returned empty logprobs')
	}
	for i, lp in res.logprobs {
		if math.is_nan(f64(lp)) || math.is_inf(f64(lp), 0) {
			return error('boot warmup NaN/Inf logit detected in ${label} (bsz=1 stride=${stride} idx=${i})')
		}
	}
	return res
}

fn run_boot_warmup(mut qm &qwen4.Qwen4ExpModel, snap &config.RuntimeConfig) !int {
	shapes := plan_warmup_shapes(snap.graph_buckets, snap.draft_tokens, snap.max_batch_size)
	use_graphs := snap.graph_buckets.len > 0
	mut pos := 0
	mut warm_tok := u32(1)
	mut executed := 0
	for si := 0; si < shapes.len; si++ {
		sh := shapes[si]
		mut tids := []u32{len: sh.rows, init: warm_tok}
		mut poss := []i32{len: sh.rows}
		mut slens := []i32{len: sh.rows}
		mut sids := [i32(0)]
		for k := 0; k < sh.rows; k++ {
			poss[k] = i32(pos + k)
			slens[k] = i32(pos + k)
		}
		res := qm.forward_step(&infra.ForwardBatch{
			token_ids:      tids
			positions:      poss
			seq_lens:       slens
			block_table:    [i32(0)]
			slot_ids:       sids
			extra_tokens:   sh.rows
			sample_last_n:  1
			is_prefill:     sh.is_prefill
			temperature:    0.0
			want_logprobs:  !sh.is_prefill
			use_cuda_graph: !sh.is_prefill && use_graphs
		}) or {
			return error('boot warmup shape rows=${sh.rows} prefill=${sh.is_prefill} failed: ${err}')
		}
		for lp in res.logprobs {
			if math.is_nan(f64(lp)) || math.is_inf(f64(lp), 0) {
				return error('boot warmup NaN/Inf logit detected at rows=${sh.rows}')
			}
		}
		if res.next_tokens.len > 0 && res.next_tokens[0] >= 0 {
			warm_tok = u32(res.next_tokens[0])
		}
		pos += sh.rows
		executed++
	}
	// Deterministic bsz=1 self-checks: verify finite logits across stride={2,4,48},
	// prefill stride=64 (want_logprobs=true), and exact clean-state repeat parity post-64.
	max_seq := snap.max_seq_len
	mut pre2 := infra.ForwardResult{}
	mut have_pre2 := false
	if max_seq <= 0 || max_seq >= 2 {
		pre2 = run_warmup_bsz1_check(mut qm, 2, false, 'pre64_s2')!
		have_pre2 = true
		executed++
	}
	if max_seq <= 0 || max_seq >= 4 {
		run_warmup_bsz1_check(mut qm, 4, false, 'verify_s4')!
		executed++
	}
	if max_seq <= 0 || max_seq >= 48 {
		run_warmup_bsz1_check(mut qm, 48, false, 'verify_s48')!
		executed++
	}
	if max_seq <= 0 || max_seq >= 64 {
		run_warmup_bsz1_check(mut qm, 64, true, 'prefill_s64')!
		executed++
	}
	if have_pre2 {
		post2 := run_warmup_bsz1_check(mut qm, 2, false, 'post64_s2')!
		executed++
		if post2.next_tokens.len != pre2.next_tokens.len {
			return error('boot warmup determinism mismatch pre64_s2 vs post64_s2 next_tokens len: pre=${pre2.next_tokens.len} post=${post2.next_tokens.len}')
		}
		for i := 0; i < post2.next_tokens.len; i++ {
			if post2.next_tokens[i] != pre2.next_tokens[i] {
				return error('boot warmup determinism mismatch pre64_s2 vs post64_s2 token[${i}]: pre=${pre2.next_tokens[i]} post=${post2.next_tokens[i]}')
			}
		}
		if post2.logprobs.len != pre2.logprobs.len {
			return error('boot warmup determinism mismatch pre64_s2 vs post64_s2 logprobs len: pre=${pre2.logprobs.len} post=${post2.logprobs.len}')
		}
		for i := 0; i < post2.logprobs.len; i++ {
			if post2.logprobs[i] != pre2.logprobs[i] {
				return error('boot warmup determinism mismatch pre64_s2 vs post64_s2 logprob[${i}]: pre=${pre2.logprobs[i]} post=${post2.logprobs[i]}')
			}
		}
	}
	chunks, alloced, used, util := qm.weight_arena_stats()
	println('[boot] weight_arena chunks=${chunks} alloced_mib=${alloced / (1024 * 1024)} used_mib=${used / (1024 * 1024)} utilization=${util:.4f}')
	qm.reset_slot_state(0)
	return executed
}

fn probe_vram_gib(model_dir string, allow_cuda bool) f64 {
	if allow_cuda && cuda.is_cuda_enabled() {
		_, total_b := cuda.mem_info_bytes() or { u64(0), u64(0) }
		if total_b > 0 {
			return f64(total_b) / f64(u64(1) << 30)
		}
	}
	host_caps := telemetry.probe_host(model_dir)
	if host_caps.vram_gib > 0.0 {
		return host_caps.vram_gib
	}
	return 95.6
}

fn is_embedding_only_model(cfg &loader_manifest.ModelConfig) bool {
	mt := cfg.model_type.to_lower()
	if mt in ['embedding_gemma2', 'embedding_gemma2_text'] {
		return true
	}
	if mt == 'gemma3_text' && cfg.arch.to_lower().contains('embedding') {
		return true
	}
	return false
}

fn print_dry_run(cfg &config.RuntimeConfig, opts &srv_http.ServerOptions, mode string) {
	println('[dry-run] mode=${mode} host=${opts.host} port=${cfg.port} served=${cfg.served_name} cache_mode=${opts.cache_mode} auth=${opts.api_key.len > 0}')
	println('[dry-run] model_dir=${cfg.model_dir} batch=${cfg.max_batch_size} seq=${cfg.max_seq_len} loop_passes=${cfg.loop_passes} buckets=${cfg.graph_buckets}')
	println('[dry-run] sealkv=${cfg.sealkv_enabled} gdn_staged=${cfg.gdn_staged} xpool=${cfg.xpool_reclaim} cow=${cfg.cow_snapshots} ple_hot=${cfg.ple_hot_rows} ple_markov=${cfg.ple_markov_pref} moe_topk=${cfg.moe_conf_topk}')
	println('[dry-run] replay_max=${cfg.replay_max_tokens} relax_veto=${cfg.replay_relax_veto} skip_mtp=${cfg.replay_skip_mtp} batch_cap=${cfg.replay_batch_cap} ramp_cap=${cfg.replay_ramp_cap} gs_mmap=${cfg.gs_mmap_path}')
	println('[dry-run] prefill_profile=${cfg.prefill_profile} demo_tiny=${cfg.demo_tiny} gpu_health_s=${cfg.gpu_health_interval_s} stall_s=${cfg.stall_sentinel_s} exit_dead=${cfg.exit_if_gpu_dead} drop_cache=${cfg.drop_cache_on_exit}')
	println('[dry-run] ui_locale=${cfg.ui_locale} tui_sixel=${cfg.tui_sixel} otlp=${cfg.otlp_endpoint.len > 0} tls=${cfg.tls_cert_path.len > 0 && cfg.tls_key_path.len > 0} cidrs=${cfg.allowed_cidrs} lifeline_ppid=${cfg.lifeline_ppid}')
	println('[dry-run] seccomp_af_vsock_deny=${security.seccomp_af_vsock_deny_rule_json()}')
	host_caps := telemetry.probe_host(cfg.model_dir)
	vram_gib := probe_vram_gib(cfg.model_dir, false)
	bw_gbs := infer_gpu_bw_gbs(&host_caps)
	rep := planner.compute_plan(*cfg, vram_gib, bw_gbs)
	planner.print_plan(rep, *cfg)
}

fn require_flag_val(flag string, has_eq bool, eq_val string, args []string, i int) (string, int) {
	if has_eq {
		return eq_val, i
	}
	if i + 1 >= args.len || args[i + 1].starts_with('--') {
		eprintln('[engine-synthesis] missing value for ${flag}')
		exit(2)
	}
	return args[i + 1], i + 1
}

fn parse_cli_int_range(flag string, raw string, min_v int, max_v int) int {
	n := strconv.atoi(raw.trim_space()) or {
		eprintln('[engine-synthesis] invalid integer for ${flag}: ${raw}')
		exit(2)
	}
	if n < min_v || n > max_v {
		eprintln('[engine-synthesis] ${flag} out of range [${min_v}..${max_v}]: ${n}')
		exit(2)
	}
	return n
}

fn parse_cli_f64_range(flag string, raw string, min_v f64, max_v f64) f64 {
	f := strconv.atof64(raw.trim_space()) or {
		eprintln('[engine-synthesis] invalid float for ${flag}: ${raw}')
		exit(2)
	}
	if math.is_nan(f) || math.is_inf(f, 0) {
		eprintln('[engine-synthesis] ${flag} must be a finite float: ${raw}')
		exit(2)
	}
	if f < min_v || f > max_v {
		eprintln('[engine-synthesis] ${flag} out of range [${min_v}..${max_v}]: ${f}')
		exit(2)
	}
	return f
}

fn parse_cli_bool(flag string, raw string) bool {
	v := raw.trim_space().to_lower()
	if v in ['1', 'true', 'yes', 'on'] {
		return true
	}
	if v in ['0', 'false', 'no', 'off'] {
		return false
	}
	eprintln('[engine-synthesis] invalid boolean for ${flag}: ${raw}')
	exit(2)
}

fn run_plan_mode(snap &config.RuntimeConfig) {
	host_caps := telemetry.probe_host(snap.model_dir)
	vram_gib := if host_caps.vram_gib > 0.0 { host_caps.vram_gib } else { 95.6 }
	bw_gbs := infer_gpu_bw_gbs(&host_caps)
	rep := planner.validate_plan(*snap, vram_gib, bw_gbs) or {
		eprintln('[engine-synthesis] --plan warning: ${err}')
		planner.compute_plan(*snap, vram_gib, bw_gbs)
	}
	planner.print_plan(rep, *snap)
}

fn run_doctor_mode(snap &config.RuntimeConfig) {
	host_caps := telemetry.probe_host(snap.model_dir)
	rep := telemetry.run_operator_doctor(host_caps, snap.model_dir, snap.port)
	print(telemetry.format_doctor_report(rep))
	pf := evaluate_doctor_preflight(snap, &rep) or {
		eprintln('[engine-synthesis] --doctor preflight registry error: ${err}')
		exit(1)
	}
	println('[preflight] ok=${pf.ok} pass=${pf.pass_count} warn=${pf.warn_count} fail=${pf.fail_count}')
	if !rep.overall_ok || !pf.ok {
		exit(1)
	}
}

fn run_calibrate_mode(snap &config.RuntimeConfig) {
	host_caps := telemetry.probe_host(snap.model_dir)
	bw_gbs := infer_gpu_bw_gbs(&host_caps)
	rec := telemetry.autotune_runtime_knobs(telemetry.ModelFitSpec{
		name:            snap.served_name
		params_b:        35.0
		active_params_b: 3.0
		context_len:     snap.max_seq_len
		batch_size:      snap.max_batch_size
	}, host_caps, bw_gbs)
	println('[calibrate] verdict=${rec.fit.verdict} kv_codec=${rec.kv_codec} chunk_size=${rec.chunk_size} max_batch=${rec.max_batch_size} max_seq=${rec.max_seq_len} draft=${rec.draft_tokens} profile=${rec.profile} est_tps=${rec.fit.est_decode_tps:.1f}')
}

fn run_tui_mode(snap &config.RuntimeConfig) {
	host_caps := telemetry.probe_host(snap.model_dir)
	dash := es_cli.render_tui_dashboard(es_cli.TuiMetricsSnapshot{
		model_name:     snap.served_name
		vram_total_gib: host_caps.vram_gib
		history_tps:    [0.0]
	}, 80, 12, snap.tui_sixel)
	println(dash)
}

const inspect_header_read_cap = 64 * 1024 * 1024

fn read_file_prefix_capped(path string, cap_bytes int) ![]u8 {
	if path.len == 0 {
		return error('empty file path')
	}
	if !os.is_file(path) {
		return error('file not found: ${path}')
	}
	fsize := os.file_size(path)
	if fsize == 0 {
		return error('file is empty: ${path}')
	}
	to_read := if fsize < u64(cap_bytes) { int(fsize) } else { cap_bytes }
	mut f := os.open(path)!
	defer {
		f.close()
	}
	buf := f.read_bytes(to_read)
	if buf.len == 0 {
		return error('failed to read bytes from: ${path}')
	}
	return buf
}

fn print_fitq_header_summary(f &fitq.FitqFile, label string) {
	names_list := fitq.fitq_enumerate(f)
	println('[inspect] fitq=${label} container_version=${f.container_version} snapshot=${f.snapshot} header_bytes=${f.header_len} payload_bytes=${f.payload_len} tensors=${names_list.len} source_files=${f.source_files.len} partial=${f.has_partial} drafter=${f.has_drafter} weights_sha256=${f.weights_sha256}')
	println('[inspect] fitq_names layers=${f.names.layers} experts=${f.names.experts} embedding=${f.names.embedding} head=${f.names.head}')
	for name in names_list {
		info := fitq.fitq_tensor(f, name) or { continue }
		code := if info.has_code { info.code_name } else { '-' }
		dtype := if info.dtype.len > 0 { info.dtype } else { '-' }
		println('[inspect] fitq_tensor name=${name} kind=${info.kind_name} code=${code} dtype=${dtype} shape=${info.shape} role=${info.role} rot_in=${info.rot_in} rot_out=${info.rot_out} layer=${info.layer}')
	}
}

fn inspect_fitq_file(path string, label string) ! {
	head := read_file_prefix_capped(path, 16)!
	// Auto-detect the container version from the 16-byte prefix and fail closed
	// on unknown versions before full header validation.
	runtime.fitq_parse_prefix(head)!
	f := fitq.fitq_open_file(path)!
	print_fitq_header_summary(&f, label)
}

fn inspect_espack_payload(path string, hdr &runtime.EspackHeader) !string {
	if hdr.payload_bytes == 0 || os.file_size(path) > u64(inspect_header_read_cap) {
		return ''
	}
	full := read_file_prefix_capped(path, inspect_header_read_cap)!
	hdr_len := 36 + hdr.arch.len
	if full.len < hdr_len {
		return error('.espack file truncated before payload: ${full.len} < ${hdr_len}')
	}
	payload := full[hdr_len..]
	if hdr.quant == .rans_256 {
		_, syms := runtime.decode_espack_rans256_archive(full)!
		re_arch := runtime.encode_espack_rans256_archive(hdr.arch, syms)!
		re_hdr := runtime.parse_espack_header(re_arch)!
		if re_hdr.crc32c != hdr.crc32c {
			return error('.espack rans_256 re-encode CRC mismatch for ${os.file_name(path)}')
		}
		return ' decoded_syms=${syms.len}'
	}
	if hdr.quant == .nvfp4 && payload.len >= 4 {
		// Layout: [u32 num_elements][u32 group_size][scales (n/g)*4][packed (n/2)]
		if payload.len < 8 {
			return error('.espack nvfp4 payload header truncated')
		}
		n_elem := int(u32(payload[0]) | (u32(payload[1]) << 8) | (u32(payload[2]) << 16) | (u32(payload[3]) << 24))
		gs := int(u32(payload[4]) | (u32(payload[5]) << 8) | (u32(payload[6]) << 16) | (u32(payload[7]) << 24))
		if n_elem <= 0 || gs <= 0 || n_elem % gs != 0 || gs % 2 != 0 {
			return error('.espack nvfp4 invalid geometry n_elem=${n_elem} gs=${gs}')
		}
		n_groups := n_elem / gs
		scales_bytes := n_groups * 4
		packed_bytes := n_elem / 2
		if payload.len != 8 + scales_bytes + packed_bytes {
			return error('.espack nvfp4 payload size mismatch: got ${payload.len}, want ${8 + scales_bytes + packed_bytes}')
		}
		mut scales := []f32{len: n_groups}
		for g := 0; g < n_groups; g++ {
			off := 8 + g * 4
			bits := u32(payload[off]) | (u32(payload[off + 1]) << 8) | (u32(payload[off + 2]) << 16) | (u32(payload[off + 3]) << 24)
			scales[g] = math.f32_from_bits(bits)
		}
		blk := runtime.PackedWeightBlock{
			target_format: .nvfp4
			group_size:    gs
			num_elements:  n_elem
			packed_bytes:  payload[8 + scales_bytes..8 + scales_bytes + packed_bytes].clone()
			scales:        scales
		}
		deq := runtime.decode_espack_nvfp4_to_f32(blk, false)!
		re_blk := runtime.encode_espack_f32_to_nvfp4(deq, gs, false)!
		if re_blk.packed_bytes.len != blk.packed_bytes.len {
			return error('.espack nvfp4 re-encode length mismatch')
		}
		return ' nvfp4_elems=${deq.len}'
	}
	if hdr.quant == .mxfp8_ue8m0 && payload.len >= 33 && payload.len % 33 == 0 {
		n_blocks := payload.len / 33
		n_vals := n_blocks * 32
		blk := runtime.convert_espack_mxfp8_block(payload[..n_vals], payload[n_vals..], 32)!
		return ' mxfp8_blocks=${blk.scales.len}'
	}
	return ''
}

fn inspect_pack_file(path string) !bool {
	low := path.to_lower()
	if low.ends_with('.fitq') {
		inspect_fitq_file(path, os.file_name(path))!
		return true
	}
	if low.ends_with('.gguf') {
		fsize := os.file_size(path)
		if fsize > u64(inspect_header_read_cap) {
			return error('GGUF ${os.file_name(path)} size ${fsize} exceeds inspect header read cap ${inspect_header_read_cap}; refusing partial parse')
		}
		raw := read_file_prefix_capped(path, inspect_header_read_cap)!
		mf := runtime.parse_gguf_buffer(raw)!
		re_raw := runtime.encode_gguf_minimal(mf.arch, mf.tensors, mf.split_idx, mf.split_count)
		re_mf := runtime.parse_gguf_buffer(re_raw)!
		if re_mf.arch != mf.arch || re_mf.tensors.len != mf.tensors.len {
			return error('GGUF minimal header re-encode mismatch for ${os.file_name(path)}')
		}
		println('[inspect] gguf=${os.file_name(path)} version=${mf.version} arch=${mf.arch} split=${mf.split_idx}/${mf.split_count} tensors=${mf.tensors.len}')
		return true
	}
	if low.ends_with('.espack') {
		raw := read_file_prefix_capped(path, 4096)!
		hdr := runtime.parse_espack_header(raw)!
		re_raw := runtime.encode_espack_header(hdr)
		re_hdr := runtime.parse_espack_header(re_raw)!
		if re_hdr.crc32c != hdr.crc32c {
			return error('.espack header re-encode CRC mismatch for ${os.file_name(path)}')
		}
		extra := inspect_espack_payload(path, &hdr)!
		println('[inspect] espack=${os.file_name(path)} version=${hdr.version} arch=${hdr.arch} quant=${hdr.quant} tensors=${hdr.tensor_count} payload_bytes=${hdr.payload_bytes}${extra} crc32c=0x${hdr.crc32c:08x}')
		return true
	}
	return false
}

fn run_inspect_mode(cfg &config.RuntimeConfig) ! {
	if cfg.model_dir.len == 0 {
		return error('--inspect requires --model-dir <path>')
	}
	if !os.exists(cfg.model_dir) {
		return error('--inspect path does not exist: ${cfg.model_dir}')
	}
	if os.is_file(cfg.model_dir) {
		handled := inspect_pack_file(cfg.model_dir)!
		if !handled {
			return error('unsupported --inspect file type (expected .fitq, .gguf or .espack): ${cfg.model_dir}')
		}
		return
	}
	entries := os.ls(cfg.model_dir)!
	mut gguf_parts := []runtime.GgufManifest{}
	mut gguf_count := 0
	mut espack_count := 0
	mut fitq_count := 0
	if runtime.fitq_dir_has_weights(cfg.model_dir) {
		// Validate the full FITQ model-folder contract (exactly one *.fitq,
		// required config/tokenizer/stats pairing, hashes) and print the
		// header + tensor summary. Fail closed on any violation.
		fitq_file := runtime.fitq_validate_model_folder(cfg.model_dir)!
		print_fitq_header_summary(&fitq_file, os.file_name(fitq_file.path))
		stats_raw := fitq.fitq_read_stats_sidecar(&fitq_file)!
		println('[inspect] fitq_stats_sidecar_bytes=${stats_raw.len} ok=true')
		for ei := 0; ei < entries.len; ei++ {
			entry := entries[ei]
			if entry.to_lower().ends_with('.fitq') && os.is_file(os.join_path(cfg.model_dir, entry)) {
				fitq_count++
			}
		}
	}
	for ni := 0; ni < entries.len; ni++ {
		name := entries[ni]
		full := os.join_path(cfg.model_dir, name)
		if !os.is_file(full) {
			continue
		}
		low := name.to_lower()
		if low.ends_with('.gguf') {
			fsize := os.file_size(full)
			if fsize > u64(inspect_header_read_cap) {
				return error('GGUF ${name} size ${fsize} exceeds inspect header read cap ${inspect_header_read_cap}; refusing partial parse')
			}
			raw := read_file_prefix_capped(full, inspect_header_read_cap)!
			mf := runtime.parse_gguf_buffer(raw)!
			re_raw := runtime.encode_gguf_minimal(mf.arch, mf.tensors, mf.split_idx, mf.split_count)
			re_mf := runtime.parse_gguf_buffer(re_raw)!
			if re_mf.arch != mf.arch || re_mf.tensors.len != mf.tensors.len {
				return error('GGUF minimal header re-encode mismatch for ${name}')
			}
			gguf_count++
			gguf_parts << mf
			println('[inspect] gguf=${name} version=${mf.version} arch=${mf.arch} split=${mf.split_idx}/${mf.split_count} tensors=${mf.tensors.len}')
		} else if low.ends_with('.espack') {
			raw := read_file_prefix_capped(full, 4096)!
			hdr := runtime.parse_espack_header(raw)!
			re_raw := runtime.encode_espack_header(hdr)
			re_hdr := runtime.parse_espack_header(re_raw)!
			if re_hdr.crc32c != hdr.crc32c {
				return error('.espack header re-encode CRC mismatch for ${name}')
			}
			espack_count++
			println('[inspect] espack=${name} version=${hdr.version} arch=${hdr.arch} quant=${hdr.quant} tensors=${hdr.tensor_count} payload_bytes=${hdr.payload_bytes} crc32c=0x${hdr.crc32c:08x}')
		}
	}
	if gguf_parts.len > 1 || (gguf_parts.len == 1 && gguf_parts[0].split_count > 1) {
		total_gguf_tensors := runtime.validate_split_gguf_set(gguf_parts)!
		println('[inspect] split_gguf_valid shards=${gguf_parts.len} total_tensors=${total_gguf_tensors}')
	}
	is_exlr8 := exlr8.exlr8_dir_is_release(cfg.model_dir)
	if !os.exists(os.join_path(cfg.model_dir, 'config.json')) {
		if gguf_count == 0 && espack_count == 0 && fitq_count == 0 && !is_exlr8 {
			return error('no config.json, .fitq, .gguf, .espack, or EXLR8 release found in: ${cfg.model_dir}')
		}
		return
	}
	m := runtime.load_model_manifest(cfg.model_dir)!
	mut total_tensors := 0
	mut ple_off := u64(0)
	for s in m.shards {
		total_tensors += s.tensors.len
		if s.path == m.ple_path {
			ple_off = s.data_offset
		}
	}
	total_gib := f64(m.total_bytes) / f64(u64(1) << 30)
	if is_exlr8 {
		// EXLR8 releases decode into the engine weight arena from the release
		// layout, so model.shards is intentionally empty. Report the decoded
		// tensor index that weight loading will materialize instead of 0.
		total_tensors = m.tensor_index.len
		println('[inspect] exlr8=1 manifest_valid=true decoded_tensors=${total_tensors} decoded_bytes=${m.total_bytes}')
		ref_diff := infra.exlr8_dense_cpu_reference_diff(m)!
		if ref_diff >= 0 {
			if ref_diff > f32(1e-3) {
				return error('EXLR8 CPU reference check failed: max_abs=${ref_diff}')
			}
			println('[inspect] exlr8_cpu_reference_check=1 max_abs=${ref_diff:.6f}')
		}
	}
	println('[inspect] arch=${m.cfg.arch} type=${m.cfg.model_type} layers=${m.cfg.num_hidden_layers} kv_heads=${m.cfg.num_key_value_heads} head_dim=${m.cfg.head_dim} max_pos=${m.cfg.max_position_embeddings}')
	println('[inspect] shards=${m.shards.len} tensors=${total_tensors} total=${total_gib:.2f} GiB')
	kv_h := if m.cfg.num_key_value_heads > 0 { u64(m.cfg.num_key_value_heads) } else { u64(1) }
	hd := if m.cfg.head_dim > 0 { u64(m.cfg.head_dim) } else { u64(128) }
	kv_layers := u64(if m.cfg.kv_layer_count() > 0 { m.cfg.kv_layer_count() } else { 1 })
	kv_bpt := kv_layers * 2 * kv_h * hd * 2
	card_gib := probe_vram_gib(cfg.model_dir, false)
	if arena := runtime.plan_model_arenas(m, cfg.max_batch_size, cfg.max_seq_len, kv_bpt, card_gib, cfg.total_kv_tokens, cfg.vram_reserve_gib) {
		println('[inspect] arena_plan=${arena.regions.len} regions resolved_max_batch=${arena.resolved_max_batch} cursor_mib=${arena.cursor / (1024 * 1024)} budget_mib=${arena.total_budget / (1024 * 1024)}')
	} else {
		eprintln('[inspect] warning: arena planning failed: ${err}')
	}
	if m.ple_path.len > 0 {
		mut ple := loader_ple.new_ple_table(m.ple_path, ple_off, cfg.ple_hot_rows, cfg.ple_markov_pref)
		defer {
			ple.close()
		}
		row := ple.read_row_bytes(0, 64)!
		ple_sz := os.file_size(m.ple_path)
		ple_cfg := loader_ple.PlePlannerConfig{
			total_host_ram_bytes: if ple_sz > 0 { ple_sz * 2 } else { loader_ple.ple_min_headroom_bytes * 2 }
			avail_host_ram_bytes: if ple_sz > 0 { ple_sz * 2 } else { loader_ple.ple_min_headroom_bytes * 2 }
			ple_shard_bytes:      if ple_sz > 0 { ple_sz } else { u64(row.len) }
			row_bytes:            u32(row.len)
			num_threads:          1
		}
		ple_plan := loader_ple.plan_ple_gather(ple_cfg, [u32(0)])!
		gathered := loader_ple.execute_ple_gather_cpu(row, [u32(0)], u32(row.len), &ple_plan)!
		println('[inspect] ple=${os.file_name(m.ple_path)} data_offset=${ple_off} pread_64B_ok=${row.len == 64} gather_ok=${gathered == row} mode=${ple_plan.mode} reads=${ple.disk_reads}')
	}
	tmp_dir := config.create_private_temp_dir('es_inspect')!
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mmap_tmp := os.join_path(tmp_dir, 'store.mmap')
	mut ms := draft_store.open_mmap_file(mmap_tmp, 1024)!
	defer {
		ms.close()
		os.rm(mmap_tmp) or {}
	}
	ms.insert(0xdeadbeef, 4242)
	got := ms.lookup(0xdeadbeef) or { u32(0) }
	println('[inspect] posix_mmap_roundtrip=${got == 4242}')
}

fn run_weight_keeper_mode(cfg &config.RuntimeConfig) {
	if cfg.model_dir.len == 0 {
		eprintln('[engine-synthesis] --weight-keeper requires --model-dir <path>')
		exit(2)
	}
	sock := if cfg.weight_keeper_sock.len > 0 {
		cfg.weight_keeper_sock
	} else {
		wk_dir := config.ensure_private_dir(config.private_runtime_base_dir()) or {
			eprintln('[engine-synthesis] weight-keeper runtime dir error: ${err}')
			exit(1)
		}
		os.join_path(wk_dir, 'esv-weight-keeper.sock')
	}
	runtime.run_weight_keeper_daemon(sock, cfg.model_dir, cfg.embed_host) or {
		eprintln('[engine-synthesis] weight-keeper error: ${err}')
		exit(1)
	}
}

fn capture_activation_class(mut qm &qwen4.Qwen4ExpModel, mut tok tokenizer.BpeTokenizer, prompts []string, layer int, class_id int, max_samples int) !int {
	qm.reset_slot_state(0)
	qm.steering.reset_activation_capture()
	qm.steering.begin_activation_capture(layer, class_id, max_samples)!
	mut captured := 0
	for pi := 0; pi < prompts.len; pi++ {
		prompt := prompts[pi]
		ids := tok.encode(prompt)
		if ids.len == 0 {
			return error('tokenizer produced empty prompt at index ${pi}')
		}
		if ids.len > qm.cfg.max_seq_len {
			return error('prompt ${pi} tokens ${ids.len} exceed max_seq_len ${qm.cfg.max_seq_len}')
		}
		mut toks := []u32{cap: ids.len}
		mut poss := []i32{cap: ids.len}
		for i, tid in ids {
			toks << tid
			poss << i32(i)
		}
		before := qm.steering.activation_capture_count()
		res := qm.forward_step(&infra.ForwardBatch{
			token_ids:      toks
			positions:      poss
			seq_lens:       [i32(ids.len)]
			block_table:    [i32(0)]
			slot_ids:       [i32(0)]
			extra_tokens:   ids.len
			sample_last_n:  1
			is_prefill:     true
			temperature:    0.0
			want_logprobs:  false
			use_cuda_graph: false
		}) or { return error('abliterate forward failed on prompt ${pi}: ${err}') }
		if res.next_tokens.len == 0 {
			return error('abliterate forward returned no tokens for prompt ${pi}')
		}
		after := qm.steering.activation_capture_count()
		if after <= before {
			return error('abliterate capture recorded no activation for prompt ${pi} at layer ${layer}')
		}
		captured += after - before
	}
	qm.steering.end_activation_capture()
	return captured
}

// run_abliterate_mode runs real forward passes over positive/negative prompt
// files, captures live layer activations, computes a Fisher-LDA direction, and
// writes an orthogonalized weight safetensors artifact.
fn run_abliterate_mode(snap &config.RuntimeConfig, layer int, pos_path string, neg_path string, out_path string, tensor_name string, strength f32, second_alpha f32, max_samples int) ! {
	if snap.model_dir.len == 0 {
		return error('--abliterate-bake requires --model-dir <path>')
	}
	if pos_path.len == 0 || neg_path.len == 0 {
		return error('--abliterate-bake requires --abl-pos-file and --abl-neg-file')
	}
	if out_path.len == 0 {
		return error('--abliterate-bake requires --abl-out <path>')
	}
	if !cuda.is_cuda_enabled() {
		return error('--abliterate-bake requires a live CUDA runtime for activation capture')
	}
	manifest := runtime.load_model_manifest(snap.model_dir)!
	vram_gib := probe_vram_gib(snap.model_dir, true)
	mut qm := build_qwen4_exp_from_env(*snap, manifest, vram_gib)!
	defer {
		qm.close()
	}
	qm.init_device_arenas(false)!
	qm.load_weights(false)!
	if layer < 0 || layer >= qm.layers.len {
		return error('--abl-layer ${layer} out of range [0, ${qm.layers.len})')
	}
	mut tok := tokenizer.load_bpe_tokenizer(snap.model_dir)!
	pos_prompts := read_abl_prompts(pos_path)!
	neg_prompts := read_abl_prompts(neg_path)!
	eff_max := if max_samples > 0 { max_samples } else { 8 }
	if pos_prompts.len > eff_max || neg_prompts.len > eff_max {
		return error('prompt counts (pos=${pos_prompts.len} neg=${neg_prompts.len}) exceed --abl-max-samples=${eff_max}')
	}
	pos_n := capture_activation_class(mut qm, mut tok, pos_prompts, layer, 1, eff_max)!
	neg_n := capture_activation_class(mut qm, mut tok, neg_prompts, layer, 2, eff_max)!
	dir := qm.steering.calibrate_direction(layer, f32(1e-4), f32(1.0), second_alpha)!
	mut norm := f64(0.0)
	for v in dir.primary_dir {
		norm += f64(v) * f64(v)
	}
	norm = math.sqrt(norm)
	mut tname := tensor_name.trim_space()
	if tname.len == 0 {
		for cand in [
			'model.layers.${layer}.self_attn.o_proj.weight',
			'model.language_model.layers.${layer}.self_attn.o_proj.weight',
			'model.layers.${layer}.linear_attn.out_proj.weight',
			'model.language_model.layers.${layer}.linear_attn.out_proj.weight',
		] {
			if _ := manifest.find_tensor(cand) {
				tname = cand
				break
			}
		}
	}
	if tname.len == 0 {
		return error('no abliteration target weight tensor found for layer ${layer}; pass --abl-tensor <name>')
	}
	rep := adapters.bake_safetensors_tensor(snap.model_dir, tname, dir.primary_dir, strength, out_path)!
	println('[abliterate] layer=${layer} pos=${pos_n} neg=${neg_n} dir_dim=${dir.primary_dir.len} dir_norm=${norm:.4f} strength=${strength} tensor=${rep.tensor_name} rows=${rep.rows} cols=${rep.cols} residual=${rep.max_direction_residual} out=${rep.out_path}')
}
