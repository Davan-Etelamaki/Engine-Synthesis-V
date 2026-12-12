module main

import config
import cuda
import draft
import kv
import loader
import math
import model
import net
import os
import planner
import server
import storage
import strconv
import substrate
import sync.stdatomic
import time
import tokenizer
import truth

#include <signal.h>

fn C.signal(int, voidptr) voidptr

struct ShutdownState {
mut:
	requested i64
}

const g_shutdown = &ShutdownState{}

fn on_shutdown_signal(sig os.Signal) {
	_ = sig
	stdatomic.store_i64(&g_shutdown.requested, 1)
}

fn shutdown_requested() bool {
	return stdatomic.load_i64(&g_shutdown.requested) != 0
}

fn serve_tcp_conn_bounded(mut h server.Handler, mut conn net.TcpConn, sem chan bool) {
	defer {
		_ = <-sem
	}
	server.serve_tcp_conn(mut h, mut conn)
}

fn sync_cache_mode(mut cfg config.RuntimeConfig, mut opts server.ServerOptions, raw_mode string) {
	opts.cache_mode = raw_mode
	upper := raw_mode.trim_space().to_upper()
	if upper.contains('NVFP4') || upper.contains('FP4') {
		cfg.nvfp4_online = true
	} else if upper.contains('FP16') || upper.contains('BF16') || upper.contains('FP8') {
		cfg.nvfp4_online = false
	}
}

fn infer_gpu_bw_gbs(caps substrate.HostCapabilities) f64 {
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

fn parse_env_bool(val string) bool {
	v := val.trim_space().to_lower()
	return v in ['1', 'true', 'yes', 'on']
}

fn env_first(keys []string) ?string {
	for k in keys {
		v := os.getenv_opt(k) or { continue }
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
fn apply_env_overrides(mut cfg config.RuntimeConfig, mut opts server.ServerOptions) {
	if v := env_first(['ESV_MODEL_PATH', 'EXL3_MODEL_PATH', 'MODEL_PATH', 'EXL3_MODEL_DIR']) {
		cfg.model_dir = v
	}
	if v := env_first(['ESV_SERVED_NAME', 'EXL3_SERVED_NAME']) {
		cfg.served_name = v
	}
	if v := env_first(['ESV_PORT', 'EXL3_PORT', 'QWEN_EXL3_PORT', 'PORT']) {
		p := v.int()
		if p > 0 {
			cfg.port = p
		}
	}
	if v := env_first(['ESV_HOST', 'EXL3_HOST', 'HOST']) {
		opts.host = v
	}
	if v := env_first(['ESV_API_KEY', 'EXL3_API_KEY', 'API_KEY']) {
		cfg.api_key = v
		opts.api_key = v
	}
	if v := env_first(['ESV_MAX_BATCH_SIZE', 'EXL3_MAX_BATCH_SIZE', 'QWEN_EXL3_MAX_RUNNING', 'QWEN_EXL3_CONTEXTS', 'MAX_BATCH_SIZE']) {
		n := v.int()
		if n > 0 {
			cfg.max_batch_size = n
			cfg.contexts = n
		}
	}
	if v := env_first(['ESV_MAX_SEQ', 'EXL3_MAX_SEQ', 'QWEN_EXL3_CONTEXT_SIZE', 'MAX_SEQ_LEN', 'CONTEXT_SIZE']) {
		n := v.int()
		if n > 0 {
			cfg.max_seq_len = n
		}
	}
	if v := env_first(['EXL3_TOTAL_KV_TOKENS']) {
		n := strconv.parse_int(v.trim_space(), 10, 64) or { -1 }
		if n >= 0 {
			cfg.total_kv_tokens = n
		}
	}
	if v := env_first(['ESV_VRAM_RESERVE_GIB', 'EXL3_VRAM_RESERVE_GIB', 'QWEN_EXL3_RESERVE_GIB']) {
		if f := strconv.atof64(v.trim_space()) {
			cfg.vram_reserve_gib = f
		}
	}
	if v := env_first(['ESV_CHUNK_SIZE', 'EXL3_CHUNK_SIZE', 'QWEN_EXL3_CHUNK_SIZE']) {
		n := v.int()
		if n > 0 {
			cfg.chunk_size = n
			if cfg.shared_chunk_size > n {
				cfg.shared_chunk_size = n
			}
		}
	}
	if v := env_first(['EXL3_SYSMEM_KV_MB', 'QWEN_EXL3_SYSMEM_KV_MB']) {
		if n := strconv.atoi(v.trim_space()) {
			if n >= 0 {
				cfg.sysmem_kv_mb = n
			}
		}
	}
	if v := env_first(['EXL3_SYSMEM_RECURRENT_MB', 'QWEN_EXL3_SYSMEM_RECURRENT_MB']) {
		if n := strconv.atoi(v.trim_space()) {
			if n >= 0 {
				cfg.sysmem_recurrent_mb = n
			}
		}
	}
	if v := env_first(['EXL3_SYSMEM_MM_MB', 'QWEN_EXL3_SYSMEM_MM_MB']) {
		if n := strconv.atoi(v.trim_space()) {
			if n >= 0 {
				cfg.sysmem_multimodal_mb = n
			}
		}
	}
	if v := env_first(['EXL3_RECURRENT_PP', 'QWEN_EXL3_RECURRENT_PP']) {
		if n := strconv.atoi(v.trim_space()) {
			if n >= 0 {
				cfg.recurrent_checkpoint_interval_pp = n
			}
		}
	}
	if v := env_first(['EXL3_DISK_CACHE_MB', 'QWEN_EXL3_DISK_CACHE_MB']) {
		if n := strconv.atoi(v.trim_space()) {
			if n >= 0 {
				cfg.disk_cache_mb = n
				cfg.disk_tier_limit_gb = (n + 1023) / 1024
			}
		}
	}
	if v := env_first(['EXL3_PAGE_SIZE']) {
		n := v.int()
		if n > 0 {
			cfg.page_size = n
		}
	}
	if v := env_first(['EXL3_NVFP4_ONLINE']) {
		on := parse_env_bool(v)
		cfg.nvfp4_online = on
		opts.cache_mode = if on { 'NVFP4' } else { 'FP16' }
	}
	if v := env_first(['QWEN_EXL3_CACHE_MODE', 'CACHE_MODE']) {
		sync_cache_mode(mut cfg, mut opts, v)
	}
	if v := env_first(['EXL3_HC_INT8']) {
		cfg.hc_int8 = parse_env_bool(v)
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
			n := v.int()
			if n >= 0 {
				cfg.ple_hot_rows = n
			}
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
			if parsed := config.parse_buckets(v) {
				cfg.graph_buckets = parsed
			}
		}
	}
	if v := env_first(['EXL3_MOE_CONF_TOPK']) {
		cfg.moe_conf_topk = parse_env_bool(v)
	}
	if v := env_first(['EXL3_MOE_CONF_THRESH']) {
		cfg.moe_conf_thresh = v.f32()
	}
	if v := env_first(['EXL3_DRAFT_TOKENS', 'QWEN_EXL3_DRAFT_TOKENS']) {
		n := v.int()
		if n >= 0 {
			cfg.draft_tokens = n
			cfg.mtp_draft_tokens = n
		}
	}
	if v := env_first(['EXL3_HYBRID_TOKENS', 'QWEN_EXL3_HYBRID_TOKENS']) {
		n := v.int()
		if n >= 0 {
			cfg.hybrid_tokens = n
		}
	}
	if v := env_first(['QWEN_EXL3_NGRAM_MATCH']) {
		n := v.int()
		if n > 0 {
			cfg.min_gs_draft_len = n
		}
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
			'0', 'false' { 'false' }
			'1', 'true' { 'true' }
			else { 'auto' }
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
		n := v.int()
		if n > 0 {
			cfg.replay_max_tokens = n
		}
	}
	if v := env_first(['EXL3_REPLAY_RELAX_VETO']) {
		cfg.replay_relax_veto = parse_env_bool(v)
	}
	if v := env_first(['EXL3_DEV_EXTENTS']) {
		cfg.dev_extents = parse_env_bool(v)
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
			p := if pv := env_first(['EXL3_LOOPED_QWEN_PASSES']) { pv.int() } else { 0 }
			cfg.loop_passes = if p > 1 { p } else { 2 }
		} else {
			cfg.loop_passes = 1
		}
	} else if v := env_first(['EXL3_LOOPED_QWEN_PASSES']) {
		p := v.int()
		if p > 0 {
			cfg.loop_passes = p
		}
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
		if low in ['mtp', 'dflash', 'ngram', 'off'] {
			cfg.draft_mode = low
			has_draft_mode_override = true
		} else if low == 'disabled' {
			cfg.draft_mode = 'off'
			has_draft_mode_override = true
		}
	}
	if !has_draft_mode_override {
		if v := env_first(['QWEN_EXL3_MTP']) {
			if v.trim_space() == '0' {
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
		if f := strconv.atof64(v.trim_space()) {
			cfg.loopcd_omega = f32(f)
		}
	}
	if v := env_first(['EXL3_LOOPCD_REF']) {
		if n := strconv.atoi(v.trim_space()) {
			cfg.loopcd_ref = n
		}
	}
	if v := env_first(['EXL3_ANSWER_TEMP']) {
		if f := strconv.atof64(v.trim_space()) {
			cfg.answer_temp = f32(f)
		}
	}
	if v := env_first(['EXL3_KVA_SPLIT_LAYER']) {
		if n := strconv.atoi(v.trim_space()) {
			cfg.kva_split_layer = n
		}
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
		if n := strconv.atoi(v.trim_space()) {
			if n >= 0 {
				cfg.kv_resident_tokens = n
			}
		}
	}
	if v := env_first(['EXL3_EMBED_HOST']) {
		cfg.embed_host = parse_env_bool(v)
	}
	if v := env_first(['EXL3_PREFILL_HEAD_ALIAS']) {
		cfg.prefill_head_alias = parse_env_bool(v)
	}
	if v := env_first(['ESV_KV_CODEC', 'EXL3_KV_CODEC']) {
		low := v.trim_space().to_lower()
		if low in ['nvfp4', 'fp8', 'fp8_e4m3', 'q8', 'k8v8', 'k8v4', 'k4v4', 'turbo4', 'fp16', 'tq3', 'tq4'] {
			cfg.kv_codec = low
		}
	}
	if v := env_first(['ESV_POWER_MODE', 'EXL3_POWER_MODE']) {
		low := v.trim_space().to_lower()
		if low in ['full', 'auto', 'eco'] {
			cfg.power_mode = low
		}
	}
	if v := env_first(['ESV_DETERMINISTIC', 'EXL3_DETERMINISTIC']) {
		cfg.deterministic = parse_env_bool(v)
	}
	if v := env_first(['ESV_PREFILL_YIELD_CHUNKS', 'EXL3_PREFILL_YIELD_CHUNKS']) {
		if n := strconv.atoi(v.trim_space()) {
			if n >= 0 {
				cfg.prefill_yield_chunks = n
			}
		}
	}
	if v := env_first(['ESV_WARMUP', 'EXL3_WARMUP']) {
		cfg.warmup = parse_env_bool(v)
	}
	if v := env_first(['ESV_PREFILL_PROFILE']) {
		config.apply_prefill_profile(mut cfg, v) or {}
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
		if n := strconv.atoi(v.trim_space()) {
			if n > 0 {
				cfg.request_log_max_mb = n
			}
		}
	}
	if v := env_first(['ESV_DROP_CACHE_ON_EXIT']) {
		cfg.drop_cache_on_exit = parse_env_bool(v)
	}
	if v := env_first(['ESV_GPU_HEALTH_INTERVAL_S']) {
		if n := strconv.atoi(v.trim_space()) {
			if n > 0 {
				cfg.gpu_health_interval_s = n
			}
		}
	}
	if v := env_first(['ESV_STALL_SENTINEL_S', 'VLLM_ENGINE_STALL_SENTINEL_S']) {
		if n := strconv.atoi(v.trim_space()) {
			if n >= 0 {
				cfg.stall_sentinel_s = n
			}
		}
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
	println('  --inspect          Inspect safetensors manifest, PLE pread, and POSIX mmap store')
	println('  --trace-layers     Trace Qwen4Exp layer specs and arena offsets')
	println('  --conformance      Run deterministic CPU conformance suite')
	println('  --verify-mtp       Run fast GPU MTP stage probe and 12-hypothesis acceptance check')
	println('  --kld              Run KLD / NLL / perplexity evaluation on --model-dir')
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
	cap_rows := if max_rows > 64 { 64 } else if max_rows < 1 { 1 } else { max_rows }
	for r in [1, 1 + if draft_tokens > 0 { draft_tokens } else { 0 }] {
		if r >= 1 && r <= cap_rows && r !in seen {
			seen[r] = true
			shapes << WarmupShape{
				rows:       r
				is_prefill: false
			}
		}
	}
	for b in graph_buckets {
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

fn run_boot_warmup(mut qm model.Qwen4ExpModel, snap config.RuntimeConfig) !int {
	shapes := plan_warmup_shapes(snap.graph_buckets, snap.draft_tokens, snap.max_batch_size)
	use_graphs := snap.graph_buckets.len > 0
	mut pos := 0
	mut warm_tok := u32(1)
	mut executed := 0
	for sh in shapes {
		mut tids := []u32{len: sh.rows, init: warm_tok}
		mut poss := []i32{len: sh.rows}
		mut slens := []i32{len: sh.rows}
		mut sids := []i32{len: sh.rows, init: i32(0)}
		for k := 0; k < sh.rows; k++ {
			poss[k] = i32(pos + k)
			slens[k] = i32(pos + k)
		}
		res := qm.forward_step(model.ForwardBatch{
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
	host_caps := substrate.probe_host(model_dir)
	if host_caps.vram_gib > 0.0 {
		return host_caps.vram_gib
	}
	return 95.6
}

fn is_embedding_only_model(cfg loader.ModelConfig) bool {
	mt := cfg.model_type.to_lower()
	if mt in ['embedding_gemma2', 'embedding_gemma2_text'] {
		return true
	}
	if mt == 'gemma3_text' && cfg.arch.to_lower().contains('embedding') {
		return true
	}
	return false
}

fn print_dry_run(cfg config.RuntimeConfig, opts server.ServerOptions, mode string) {
	println('[dry-run] mode=${mode} host=${opts.host} port=${cfg.port} served=${cfg.served_name} cache_mode=${opts.cache_mode} auth=${opts.api_key.len > 0}')
	println('[dry-run] model_dir=${cfg.model_dir} batch=${cfg.max_batch_size} seq=${cfg.max_seq_len} loop_passes=${cfg.loop_passes} buckets=${cfg.graph_buckets}')
	println('[dry-run] sealkv=${cfg.sealkv_enabled} gdn_staged=${cfg.gdn_staged} xpool=${cfg.xpool_reclaim} cow=${cfg.cow_snapshots} ple_hot=${cfg.ple_hot_rows} ple_markov=${cfg.ple_markov_pref} moe_topk=${cfg.moe_conf_topk}')
	println('[dry-run] replay_max=${cfg.replay_max_tokens} relax_veto=${cfg.replay_relax_veto} skip_mtp=${cfg.replay_skip_mtp} batch_cap=${cfg.replay_batch_cap} ramp_cap=${cfg.replay_ramp_cap} gs_mmap=${cfg.gs_mmap_path}')
	println('[dry-run] prefill_profile=${cfg.prefill_profile} demo_tiny=${cfg.demo_tiny} gpu_health_s=${cfg.gpu_health_interval_s} stall_s=${cfg.stall_sentinel_s} exit_dead=${cfg.exit_if_gpu_dead} drop_cache=${cfg.drop_cache_on_exit}')
	println('[dry-run] ui_locale=${cfg.ui_locale} tui_sixel=${cfg.tui_sixel} otlp=${cfg.otlp_endpoint.len > 0} tls=${cfg.tls_cert_path.len > 0 && cfg.tls_key_path.len > 0} cidrs=${cfg.allowed_cidrs} lifeline_ppid=${cfg.lifeline_ppid}')
	host_caps := substrate.probe_host(cfg.model_dir)
	vram_gib := probe_vram_gib(cfg.model_dir, false)
	bw_gbs := infer_gpu_bw_gbs(host_caps)
	rep := planner.compute_plan(cfg, vram_gib, bw_gbs)
	planner.print_plan(rep, cfg)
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

fn main() {
	args := os.args[1..]
	if server.maybe_run_cli_tool(args) { return }
	mut cfg := config.RuntimeConfig{}
	mut opts := server.ServerOptions{}
	apply_env_overrides(mut cfg, mut opts)
	mut mode := 'serve'
	mut cli_sets := map[string]string{}
	mut kld_corpus_path := ''
	mut kld_base_out := ''
	mut kld_ref_path := ''
	mut has_draft_mode_override := false
	for i := 0; i < args.len; i++ {
		arg := args[i]
		key := if arg.contains('=') { arg.all_before('=') } else { arg }
		mut eq_val := ''
		has_eq := arg.contains('=')
		if has_eq {
			eq_val = arg.all_after('=')
		}
		match key {
			'--help', '-h' {
				print_help()
				return
			}
			'--plan' {
				mode = 'plan'
			}
			'--inspect' {
				mode = 'inspect'
			}
			'--trace-layers' {
				mode = 'trace_layers'
			}
			'--conformance' {
				mode = 'conformance'
			}
			'--verify-mtp' {
				mode = 'verify_mtp'
			}
			'--kld' {
				mode = 'kld'
			}
			'--corpus' {
				val, ni := require_flag_val('--corpus', has_eq, eq_val, args, i)
				i = ni
				kld_corpus_path = val
			}
			'--kld-base' {
				val, ni := require_flag_val('--kld-base', has_eq, eq_val, args, i)
				i = ni
				kld_base_out = val
			}
			'--ref' {
				val, ni := require_flag_val('--ref', has_eq, eq_val, args, i)
				i = ni
				kld_ref_path = val
			}
			'--serve' {
				mode = 'serve'
			}
			'--dry-run' {
				opts.dry_run = true
			}
			'--model-dir' {
				val, ni := require_flag_val('--model-dir', has_eq, eq_val, args, i)
				i = ni
				cfg.model_dir = val
			}
			'--served-name' {
				val, ni := require_flag_val('--served-name', has_eq, eq_val, args, i)
				i = ni
				cfg.served_name = val
			}
			'--pooling' {
				val, ni := require_flag_val('--pooling', has_eq, eq_val, args, i)
				i = ni
				pm := val.to_lower().trim_space()
				if pm != 'mean' && pm != 'last' {
					eprintln('[engine-synthesis] --pooling must be mean or last, got: ${val}')
					exit(2)
				}
				cfg.pooling_mode = pm
			}
			'--host' {
				val, ni := require_flag_val('--host', has_eq, eq_val, args, i)
				i = ni
				opts.host = val
			}
			'--port' {
				val, ni := require_flag_val('--port', has_eq, eq_val, args, i)
				i = ni
				cfg.port = parse_cli_int_range('--port', val, 1, 65535)
			}
			'--api-key' {
				val, ni := require_flag_val('--api-key', has_eq, eq_val, args, i)
				i = ni
				cfg.api_key = val
				opts.api_key = val
			}
			'--max-batch-size' {
				val, ni := require_flag_val('--max-batch-size', has_eq, eq_val, args, i)
				i = ni
				n := parse_cli_int_range('--max-batch-size', val, 1, 256)
				cfg.max_batch_size = n
				cfg.contexts = n
			}
			'--max-seq-len' {
				val, ni := require_flag_val('--max-seq-len', has_eq, eq_val, args, i)
				i = ni
				cfg.max_seq_len = parse_cli_int_range('--max-seq-len', val, 64, 393216)
			}
			'--vram-reserve-gib' {
				val, ni := require_flag_val('--vram-reserve-gib', has_eq, eq_val, args, i)
				i = ni
				cfg.vram_reserve_gib = parse_cli_f64_range('--vram-reserve-gib', val, 0.0, 64.0)
			}
			'--total-kv-tokens' {
				val, ni := require_flag_val('--total-kv-tokens', has_eq, eq_val, args, i)
				i = ni
				n := strconv.parse_int(val.trim_space(), 10, 64) or {
					eprintln('[engine-synthesis] invalid integer for --total-kv-tokens: ${val}')
					exit(2)
				}
				if n < 0 {
					eprintln('[engine-synthesis] --total-kv-tokens must be >= 0: ${n}')
					exit(2)
				}
				cfg.total_kv_tokens = n
			}
			'--cache-mode' {
				val, ni := require_flag_val('--cache-mode', has_eq, eq_val, args, i)
				i = ni
				sync_cache_mode(mut cfg, mut opts, val)
			}
			'--sysmem-kv-mb' {
				val, ni := require_flag_val('--sysmem-kv-mb', has_eq, eq_val, args, i)
				i = ni
				cfg.sysmem_kv_mb = parse_cli_int_range('--sysmem-kv-mb', val, 0, 2097152)
			}
			'--sysmem-recurrent-mb' {
				val, ni := require_flag_val('--sysmem-recurrent-mb', has_eq, eq_val, args, i)
				i = ni
				cfg.sysmem_recurrent_mb = parse_cli_int_range('--sysmem-recurrent-mb', val, 0, 524288)
			}
			'--recurrent-checkpoint-interval-pp' {
				val, ni := require_flag_val('--recurrent-checkpoint-interval-pp', has_eq, eq_val, args, i)
				i = ni
				cfg.recurrent_checkpoint_interval_pp = parse_cli_int_range('--recurrent-checkpoint-interval-pp', val, 0, 262144)
			}
			'--disk-tier-path' {
				val, ni := require_flag_val('--disk-tier-path', has_eq, eq_val, args, i)
				i = ni
				cfg.disk_tier_path = val
			}
			'--disk-cache-mb' {
				val, ni := require_flag_val('--disk-cache-mb', has_eq, eq_val, args, i)
				i = ni
				mb := parse_cli_int_range('--disk-cache-mb', val, 0, 16777216)
				cfg.disk_cache_mb = mb
				cfg.disk_tier_limit_gb = (mb + 1023) / 1024
			}
			'--chunk-size' {
				val, ni := require_flag_val('--chunk-size', has_eq, eq_val, args, i)
				i = ni
				n := parse_cli_int_range('--chunk-size', val, 64, 393216)
				cfg.chunk_size = n
				if cfg.shared_chunk_size > n {
					cfg.shared_chunk_size = n
				}
			}
			'--draft-mode' {
				val, ni := require_flag_val('--draft-mode', has_eq, eq_val, args, i)
				i = ni
				dm := val.trim_space().to_lower()
				if dm == 'disabled' {
					cfg.draft_mode = 'off'
					has_draft_mode_override = true
				} else if dm in ['mtp', 'dflash', 'ngram', 'off'] {
					cfg.draft_mode = dm
					has_draft_mode_override = true
				} else {
					eprintln('[engine-synthesis] --draft-mode must be mtp, dflash, ngram, or off, got: ${val}')
					exit(2)
				}
			}
			'--draft-tokens' {
				val, ni := require_flag_val('--draft-tokens', has_eq, eq_val, args, i)
				i = ni
				n := parse_cli_int_range('--draft-tokens', val, 0, 32)
				cfg.draft_tokens = n
				cfg.mtp_draft_tokens = n
			}
			'--hybrid-tokens' {
				val, ni := require_flag_val('--hybrid-tokens', has_eq, eq_val, args, i)
				i = ni
				cfg.hybrid_tokens = parse_cli_int_range('--hybrid-tokens', val, 1, 64)
			}
			'--replay-max-tokens' {
				val, ni := require_flag_val('--replay-max-tokens', has_eq, eq_val, args, i)
				i = ni
				cfg.replay_max_tokens = parse_cli_int_range('--replay-max-tokens', val, 1, 4096)
			}
			'--gs-store' {
				val, ni := require_flag_val('--gs-store', has_eq, eq_val, args, i)
				i = ni
				cfg.gs_mmap_path = val
				cfg.gs_mmap_enabled = val.len > 0
			}
			'--ngram-ram' {
				val, ni := require_flag_val('--ngram-ram', has_eq, eq_val, args, i)
				i = ni
				cfg.ngram_ram = parse_cli_bool('--ngram-ram', val)
			}
			'--enable-thinking' {
				val, ni := require_flag_val('--enable-thinking', has_eq, eq_val, args, i)
				i = ni
				et := val.trim_space().to_lower()
				cfg.default_enable_thinking = match et {
					'auto' { 'auto' }
					'1', 'true' { 'true' }
					'0', 'false' { 'false' }
					else {
						eprintln('[engine-synthesis] --enable-thinking must be auto, true, or false, got: ${val}')
						exit(2)
					}
				}
			}
			'--debug-templates' {
				val, ni := require_flag_val('--debug-templates', has_eq, eq_val, args, i)
				i = ni
				dbg := parse_cli_bool('--debug-templates', val)
				cfg.log_prompt = dbg
				cfg.log_chat_requests = dbg
			}
			'--loop-overlay' {
				val, ni := require_flag_val('--loop-overlay', has_eq, eq_val, args, i)
				i = ni
				cfg.loop_overlay_path = val
			}
			'--warmup' {
				if has_eq {
					cfg.warmup = parse_cli_bool('--warmup', eq_val)
				} else if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					cfg.warmup = parse_cli_bool('--warmup', args[i])
				} else {
					cfg.warmup = true
				}
			}
			'--no-warmup' {
				cfg.warmup = false
			}
			'--vision' {
				val, ni := require_flag_val('--vision', has_eq, eq_val, args, i)
				i = ni
				cfg.vision_enabled = parse_cli_bool('--vision', val)
			}
			'--loop-passes' {
				val, ni := require_flag_val('--loop-passes', has_eq, eq_val, args, i)
				i = ni
				cfg.loop_passes = parse_cli_int_range('--loop-passes', val, 1, 4)
			}
			'--loopcd-omega' {
				val, ni := require_flag_val('--loopcd-omega', has_eq, eq_val, args, i)
				i = ni
				cfg.loopcd_omega = f32(parse_cli_f64_range('--loopcd-omega', val, 0.0, 2.0))
			}
			'--loopcd-ref' {
				val, ni := require_flag_val('--loopcd-ref', has_eq, eq_val, args, i)
				i = ni
				cfg.loopcd_ref = parse_cli_int_range('--loopcd-ref', val, 0, 4)
			}
			'--answer-temp' {
				val, ni := require_flag_val('--answer-temp', has_eq, eq_val, args, i)
				i = ni
				cfg.answer_temp = f32(parse_cli_f64_range('--answer-temp', val, -1.0, 2.0))
			}
			'--kva-split-layer' {
				val, ni := require_flag_val('--kva-split-layer', has_eq, eq_val, args, i)
				i = ni
				cfg.kva_split_layer = parse_cli_int_range('--kva-split-layer', val, -1, 128)
			}
			'--lora' {
				val, ni := require_flag_val('--lora', has_eq, eq_val, args, i)
				i = ni
				cfg.lora_spec = val
			}
			'--abl-proj' {
				val, ni := require_flag_val('--abl-proj', has_eq, eq_val, args, i)
				i = ni
				cfg.abl_proj_path = val
			}
			'--draft-model-dir' {
				val, ni := require_flag_val('--draft-model-dir', has_eq, eq_val, args, i)
				i = ni
				cfg.draft_model_dir = val
			}
			'--dflash-model-dir' {
				val, ni := require_flag_val('--dflash-model-dir', has_eq, eq_val, args, i)
				i = ni
				cfg.dflash_model_dir = val
			}
			'--gdn-state-fp32-mask' {
				val, ni := require_flag_val('--gdn-state-fp32-mask', has_eq, eq_val, args, i)
				i = ni
				s := val.trim_space()
				mask := if s.starts_with('0x') || s.starts_with('0X') {
					strconv.parse_uint(s[2..], 16, 64) or {
						eprintln('[engine-synthesis] invalid --gdn-state-fp32-mask: ${val}')
						exit(2)
					}
				} else {
					strconv.parse_uint(s, 10, 64) or {
						eprintln('[engine-synthesis] invalid --gdn-state-fp32-mask: ${val}')
						exit(2)
					}
				}
				cfg.gdn_state_fp32_mask = mask
			}
			'--gdn-state-fp8s-mode' {
				val, ni := require_flag_val('--gdn-state-fp8s-mode', has_eq, eq_val, args, i)
				i = ni
				cfg.gdn_state_fp8s_mode = parse_cli_int_range('--gdn-state-fp8s-mode', val, 0, 2)
			}
			'--prefix-wait-ms' {
				val, ni := require_flag_val('--prefix-wait-ms', has_eq, eq_val, args, i)
				i = ni
				cfg.prefix_wait_ms = parse_cli_int_range('--prefix-wait-ms', val, 0, 5000)
			}
			'--cjk-head-block' {
				if has_eq {
					cfg.cjk_head_block = parse_cli_bool('--cjk-head-block', eq_val)
				} else if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					cfg.cjk_head_block = parse_cli_bool('--cjk-head-block', args[i])
				} else {
					cfg.cjk_head_block = true
				}
			}
			'--kv-resident' {
				val, ni := require_flag_val('--kv-resident', has_eq, eq_val, args, i)
				i = ni
				cfg.kv_resident_tokens = parse_cli_int_range('--kv-resident', val, 0, 393216)
			}
			'--embed-host' {
				if has_eq {
					cfg.embed_host = parse_cli_bool('--embed-host', eq_val)
				} else if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					cfg.embed_host = parse_cli_bool('--embed-host', args[i])
				} else {
					cfg.embed_host = true
				}
			}
			'--prefill-head-alias' {
				if has_eq {
					cfg.prefill_head_alias = parse_cli_bool('--prefill-head-alias', eq_val)
				} else if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					cfg.prefill_head_alias = parse_cli_bool('--prefill-head-alias', args[i])
				} else {
					cfg.prefill_head_alias = true
				}
			}
			'--kv-codec' {
				val, ni := require_flag_val('--kv-codec', has_eq, eq_val, args, i)
				i = ni
				codec := val.trim_space().to_lower()
				config.validate_startup_kv_codec(codec) or {
					eprintln('[engine-synthesis] ${err}')
					exit(2)
				}
				cfg.kv_codec = codec
				sync_cache_mode(mut cfg, mut opts, kv.kv_codec_name(kv.parse_kv_codec(codec)).to_upper())
			}
			'--power-mode' {
				val, ni := require_flag_val('--power-mode', has_eq, eq_val, args, i)
				i = ni
				pm := val.trim_space().to_lower()
				if pm !in ['full', 'auto', 'eco'] {
					eprintln('[engine-synthesis] --power-mode must be full, auto, or eco, got: ${val}')
					exit(2)
				}
				cfg.power_mode = pm
			}
			'--deterministic' {
				if has_eq {
					cfg.deterministic = parse_cli_bool('--deterministic', eq_val)
				} else if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					cfg.deterministic = parse_cli_bool('--deterministic', args[i])
				} else {
					cfg.deterministic = true
				}
			}
			'--prefill-yield-chunks' {
				val, ni := require_flag_val('--prefill-yield-chunks', has_eq, eq_val, args, i)
				i = ni
				cfg.prefill_yield_chunks = parse_cli_int_range('--prefill-yield-chunks', val, 0, 64)
			}
			'--prefill-profile' {
				val, ni := require_flag_val('--prefill-profile', has_eq, eq_val, args, i)
				i = ni
				config.apply_prefill_profile(mut cfg, val) or {
					clean, _, _ := config.split_violation(err.msg())
					eprintln('[engine-synthesis] --prefill-profile error: ${clean}')
					exit(2)
				}
			}
			'--demo-tiny' {
				config.apply_demo_tiny_defaults(mut cfg)
			}
			'--request-log' {
				val, ni := require_flag_val('--request-log', has_eq, eq_val, args, i)
				i = ni
				cfg.request_log_path = val
			}
			'--request-log-max-mb' {
				val, ni := require_flag_val('--request-log-max-mb', has_eq, eq_val, args, i)
				i = ni
				cfg.request_log_max_mb = parse_cli_int_range('--request-log-max-mb', val, 1, 4096)
			}
			'--drop-cache-on-exit' {
				if has_eq {
					cfg.drop_cache_on_exit = parse_cli_bool('--drop-cache-on-exit', eq_val)
				} else if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					cfg.drop_cache_on_exit = parse_cli_bool('--drop-cache-on-exit', args[i])
				} else {
					cfg.drop_cache_on_exit = true
				}
			}
			'--gpu-health-interval' {
				val, ni := require_flag_val('--gpu-health-interval', has_eq, eq_val, args, i)
				i = ni
				cfg.gpu_health_interval_s = parse_cli_int_range('--gpu-health-interval', val, 1, 3600)
			}
			'--stall-sentinel-s' {
				val, ni := require_flag_val('--stall-sentinel-s', has_eq, eq_val, args, i)
				i = ni
				cfg.stall_sentinel_s = parse_cli_int_range('--stall-sentinel-s', val, 0, 86400)
			}
			'--exit-if-gpu-dead' {
				if has_eq {
					cfg.exit_if_gpu_dead = parse_cli_bool('--exit-if-gpu-dead', eq_val)
				} else if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					cfg.exit_if_gpu_dead = parse_cli_bool('--exit-if-gpu-dead', args[i])
				} else {
					cfg.exit_if_gpu_dead = true
				}
			}
			'--fault-log' {
				val, ni := require_flag_val('--fault-log', has_eq, eq_val, args, i)
				i = ni
				cfg.fault_log_path = val
			}
			'--cluster-hosts' {
				val, ni := require_flag_val('--cluster-hosts', has_eq, eq_val, args, i)
				i = ni
				cfg.cluster_hosts = val.trim_space()
			}
			'--doctor' {
				mode = 'doctor'
			}
			'--calibrate' {
				mode = 'calibrate'
			}
			'--tui' {
				mode = 'tui'
			}
			'--metrics-token' {
				val, ni := require_flag_val('--metrics-token', has_eq, eq_val, args, i)
				i = ni
				cfg.metrics_token = val.trim_space()
			}
			'--allowed-cidrs' {
				val, ni := require_flag_val('--allowed-cidrs', has_eq, eq_val, args, i)
				i = ni
				cfg.allowed_cidrs = val.trim_space()
			}
			'--tls-cert' {
				val, ni := require_flag_val('--tls-cert', has_eq, eq_val, args, i)
				i = ni
				cfg.tls_cert_path = val.trim_space()
			}
			'--tls-key' {
				val, ni := require_flag_val('--tls-key', has_eq, eq_val, args, i)
				i = ni
				cfg.tls_key_path = val.trim_space()
			}
			'--otlp-endpoint' {
				val, ni := require_flag_val('--otlp-endpoint', has_eq, eq_val, args, i)
				i = ni
				cfg.otlp_endpoint = val.trim_space()
			}
			'--usage-json' {
				val, ni := require_flag_val('--usage-json', has_eq, eq_val, args, i)
				i = ni
				cfg.usage_json_path = val.trim_space()
			}
			'--tui-sixel' {
				if has_eq {
					cfg.tui_sixel = parse_cli_bool('--tui-sixel', eq_val)
				} else if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					cfg.tui_sixel = parse_cli_bool('--tui-sixel', args[i])
				} else {
					cfg.tui_sixel = true
				}
			}
			'--ui-locale' {
				val, ni := require_flag_val('--ui-locale', has_eq, eq_val, args, i)
				i = ni
				loc := val.trim_space().to_lower()
				if loc !in ['en', 'es', 'de', 'fr', 'ja'] {
					eprintln('[engine-synthesis] --ui-locale must be en, es, de, fr, or ja, got: ${val}')
					exit(2)
				}
				cfg.ui_locale = loc
			}
			'--lifeline-ppid' {
				val, ni := require_flag_val('--lifeline-ppid', has_eq, eq_val, args, i)
				i = ni
				cfg.lifeline_ppid = parse_cli_int_range('--lifeline-ppid', val, 0, 4194304)
			}
			'--ledger-path' {
				val, ni := require_flag_val('--ledger-path', has_eq, eq_val, args, i)
				i = ni
				cfg.ledger_path = val.trim_space()
			}
			'--weight-keeper' {
				mode = 'weight_keeper'
			}
			'--weight-keeper-sock' {
				val, ni := require_flag_val('--weight-keeper-sock', has_eq, eq_val, args, i)
				i = ni
				cfg.weight_keeper_sock = val.trim_space()
			}
			'--set' {
				pair, ni := require_flag_val('--set', has_eq, eq_val, args, i)
				i = ni
				if !pair.contains('=') {
					eprintln('[engine-synthesis] --set expects KEY=VAL, got: ${pair}')
					exit(2)
				}
				k := pair.all_before('=').trim_space()
				v := pair.all_after('=')
				if k.len == 0 {
					eprintln('[engine-synthesis] --set empty key in: ${pair}')
					exit(2)
				}
				cli_sets[k] = v
			}
			else {
				eprintln('[engine-synthesis] unknown flag: ${arg}')
				exit(2)
			}
		}
	}

	if !has_draft_mode_override && (cfg.dflash_model_dir.len > 0 || cfg.draft_model_dir.len > 0) {
		cfg.draft_mode = 'dflash'
	}

	mut store := config.new_config_store(cfg)
	if cli_sets.len > 0 {
		_ = store.update_knobs(cli_sets) or {
			clean, _, _ := config.split_violation(err.msg())
			eprintln('[engine-synthesis] --set error: ${clean}')
			exit(2)
		}
		if k_val := cli_sets['api_key'] {
			opts.api_key = k_val
		}
	}
	if opts.dry_run || mode == 'serve' {
		config.validate_config(store.snapshot()) or {
			eprintln('[engine-synthesis] invalid config: ${err}')
			exit(2)
		}
	}
	if opts.dry_run && mode == 'serve' {
		print_dry_run(store.snapshot(), opts, mode)
		return
	}

	match mode {
		'plan' {
			snap := store.snapshot()
			host_caps := substrate.probe_host(snap.model_dir)
			vram_gib := if host_caps.vram_gib > 0.0 { host_caps.vram_gib } else { 95.6 }
			bw_gbs := infer_gpu_bw_gbs(host_caps)
			rep := planner.validate_plan(snap, vram_gib, bw_gbs) or {
				eprintln('[engine-synthesis] --plan warning: ${err}')
				planner.compute_plan(snap, vram_gib, bw_gbs)
			}
			planner.print_plan(rep, snap)
		}
		'doctor' {
			snap := store.snapshot()
			host_caps := substrate.probe_host(snap.model_dir)
			rep := substrate.run_operator_doctor(host_caps, snap.model_dir, snap.port)
			print(substrate.format_doctor_report(rep))
			if !rep.overall_ok {
				exit(1)
			}
		}
		'calibrate' {
			snap := store.snapshot()
			host_caps := substrate.probe_host(snap.model_dir)
			bw_gbs := infer_gpu_bw_gbs(host_caps)
			rec := substrate.autotune_runtime_knobs(substrate.ModelFitSpec{
				name:        snap.served_name
				params_b:    35.0
				active_params_b: 3.0
				context_len: snap.max_seq_len
				batch_size:  snap.max_batch_size
			}, host_caps, bw_gbs)
			println('[calibrate] verdict=${rec.fit.verdict} kv_codec=${rec.kv_codec} chunk_size=${rec.chunk_size} max_batch=${rec.max_batch_size} max_seq=${rec.max_seq_len} draft=${rec.draft_tokens} profile=${rec.profile} est_tps=${rec.fit.est_decode_tps:.1f}')
		}
		'tui' {
			snap := store.snapshot()
			host_caps := substrate.probe_host(snap.model_dir)
			dash := substrate.render_tui_dashboard(substrate.TuiMetricsSnapshot{
				model_name:     snap.served_name
				vram_total_gib: host_caps.vram_gib
				history_tps:    [0.0]
			}, 80, 12, snap.tui_sixel)
			println(dash)
		}
		'trace_layers' {
			if cfg.model_dir.len == 0 {
				eprintln('[engine-synthesis] --trace-layers requires --model-dir <path>')
				exit(2)
			}
			m := loader.load_model_manifest(cfg.model_dir) or {
				eprintln('[engine-synthesis] manifest error: ${err}')
				exit(1)
			}
			vram_gib := probe_vram_gib(cfg.model_dir, !opts.dry_run)
			q := model.build_qwen4_exp(store.snapshot(), m, vram_gib) or {
				eprintln('[engine-synthesis] model build error: ${err}')
				exit(1)
			}
			q.trace_layers()
		}
		'weight_keeper' {
			if cfg.model_dir.len == 0 {
				eprintln('[engine-synthesis] --weight-keeper requires --model-dir <path>')
				exit(2)
			}
			sock := if cfg.weight_keeper_sock.len > 0 {
				cfg.weight_keeper_sock
			} else {
				'/tmp/esv-weight-keeper.sock'
			}
			loader.run_weight_keeper_daemon(sock, cfg.model_dir, cfg.embed_host) or {
				eprintln('[engine-synthesis] weight-keeper error: ${err}')
				exit(1)
			}
		}
		'inspect' {
			if cfg.model_dir.len == 0 {
				eprintln('[engine-synthesis] --inspect requires --model-dir <path>')
				exit(2)
			}
			m := loader.load_model_manifest(cfg.model_dir) or {
				eprintln('[engine-synthesis] inspect error: ${err}')
				exit(1)
			}
			mut total_tensors := 0
			mut ple_off := u64(0)
			for s in m.shards {
				total_tensors += s.tensors.len
				if s.path == m.ple_path {
					ple_off = s.data_offset
				}
			}
			total_gib := f64(m.total_bytes) / f64(u64(1) << 30)
			println('[inspect] arch=${m.cfg.arch} type=${m.cfg.model_type} layers=${m.cfg.num_hidden_layers} kv_heads=${m.cfg.num_key_value_heads} head_dim=${m.cfg.head_dim} max_pos=${m.cfg.max_position_embeddings}')
			println('[inspect] shards=${m.shards.len} tensors=${total_tensors} total=${total_gib:.2f} GiB')
			if m.ple_path.len > 0 {
				mut ple := loader.new_ple_table(m.ple_path, ple_off, cfg.ple_hot_rows, cfg.ple_markov_pref)
				row := ple.read_row_bytes(0, 64) or {
					eprintln('[engine-synthesis] ple pread error: ${err}')
					exit(1)
				}
				ple.close()
				println('[inspect] ple=${os.file_name(m.ple_path)} data_offset=${ple_off} pread_64B_ok=${row.len == 64} reads=${ple.disk_reads}')
			}
			mmap_tmp := '/tmp/es_inspect_store_${os.getpid()}.mmap'
			mut ms := draft.open_mmap_file(mmap_tmp, 1024) or {
				eprintln('[engine-synthesis] mmap error: ${err}')
				exit(1)
			}
			ms.insert(0xdeadbeef, 4242)
			got := ms.lookup(0xdeadbeef) or { u32(0) }
			ms.close()
			os.rm(mmap_tmp) or {}
			println('[inspect] posix_mmap_roundtrip=${got == 4242}')
		}
		'verify_mtp' {
			snap := store.snapshot()
			if snap.model_dir.len == 0 {
				eprintln('[engine-synthesis] --verify-mtp requires --model-dir')
				exit(1)
			}
			manifest := loader.load_model_manifest(snap.model_dir) or {
				eprintln('[engine-synthesis] manifest error: ${err}')
				exit(1)
			}
			vram_gib := probe_vram_gib(snap.model_dir, true)
			mut qm := model.build_qwen4_exp(snap, manifest, vram_gib) or {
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
			_ = qm.load_weights(false) or {
				eprintln('[engine-synthesis] weight load error: ${err}')
				exit(1)
			}
			tok_path := os.join_path(snap.model_dir, 'tokenizer.json')
			mut prompt_ids := []u32{}
			if os.is_file(tok_path) {
				mut tok := tokenizer.load_bpe_tokenizer(tok_path) or {
					eprintln('[engine-synthesis] tokenizer error: ${err}')
					exit(1)
				}
				prompt_ids = tok.encode('<|im_start|>user\nExplain how paged KV caches work in GPU LLM inference engines.<|im_end|>\n<|im_start|>assistant\n')
			} else {
				prompt_ids = [u32(151644), 872, 198, 791, 6864, 315, 9822, 374, 151645]
			}
			qm.run_verify_mtp(prompt_ids) or {
				eprintln('[engine-synthesis] --verify-mtp error: ${err}')
				exit(1)
			}
		}
		'conformance' {
			vec_dir := os.join_path(os.dir(os.executable()), '..', 'tests', 'conformance')
			fallback_dir := 'tests/conformance'
			dir := if os.is_dir(fallback_dir) { fallback_dir } else { vec_dir }
			results := truth.run_all_conformance(dir) or {
				eprintln('[engine-synthesis] conformance error: ${err}')
				exit(1)
			}
			mut all_ok := true
			for r in results {
				status := if r.passed { 'PASS' } else { 'FAIL' }
				println('[conformance] ${status} ${r.vector_name} (max_err=${r.max_abs_err}, ${r.detail})')
				if !r.passed {
					all_ok = false
				}
			}
			if cfg.model_dir.len > 0 {
				tok_path := os.join_path(cfg.model_dir, 'tokenizer.json')
				if os.is_file(tok_path) {
					mut tok := tokenizer.load_bpe_tokenizer(tok_path) or {
						eprintln('[engine-synthesis] tokenizer error: ${err}')
						exit(1)
					}
					sample := '<|im_start|>user\nhi<|im_end|>'
					ids := tok.encode(sample)
					dec := tok.decode(ids)
					println('[conformance] PASS tokenizer_bpe (vocab=${tok.vocab.len}, merges=${tok.merges.len}, roundtrip=${dec == sample})')
					if dec != sample {
						exit(1)
					}
				}
			}
			if !all_ok {
				exit(1)
			}
		}
		'kld' {
			snap := store.snapshot()
			if snap.deterministic {
				cuda.set_deterministic_mode(true)
			}
			mut acc := truth.KldDetailedAccumulator{}
			if snap.model_dir.len == 0 || opts.dry_run || !cuda.is_cuda_enabled() {
				// Deterministic CPU/dry-run KLD self-check when no live GPU model is active.
				synth_logits := [f32(2.0), 0.5, -0.5, -1.0]
				ref_lp := truth.log_softmax_f64(synth_logits)
				acc.observe_logits_f32(synth_logits, u32(0), ref_lp)
				rep := acc.finalize()
				println('[kld] mode=dry_run tokens=${rep.tokens} nll=${rep.nll:.4f} ppl=${rep.ppl:.4f} delta_ppl=${rep.delta_ppl:.6f} top1=${rep.top1_match:.4f} top5=${rep.top5_match:.4f} kld_mean=${rep.kld_mean:.6f} kld_median=${rep.kld_median:.6f} kld_p95=${rep.kld_p95:.6f} kld_max=${rep.kld_max:.6f} kld_sym=${rep.kld_sym_mean:.6f}')
			} else {
				manifest := loader.load_model_manifest(snap.model_dir) or {
					eprintln('[engine-synthesis] --kld manifest error: ${err}')
					exit(1)
				}
				vram_gib := probe_vram_gib(snap.model_dir, true)
				mut qm := model.build_qwen4_exp(snap, manifest, vram_gib) or {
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
				_ = qm.load_weights(false) or {
					eprintln('[engine-synthesis] --kld weight load error: ${err}')
					exit(1)
				}
				corpus_text := if kld_corpus_path.len > 0 {
					os.read_file(kld_corpus_path) or {
						eprintln('[engine-synthesis] --kld cannot read --corpus ${kld_corpus_path}: ${err}')
						exit(1)
					}
				} else {
					truth.default_kld_corpus_text()
				}
				tok_path := os.join_path(snap.model_dir, 'tokenizer.json')
				mut eval_ids := []u32{}
				if os.is_file(tok_path) {
					if mut tok := tokenizer.load_bpe_tokenizer(tok_path) {
						enc := tok.encode(corpus_text)
						if enc.len >= 2 {
							eval_ids = enc.clone()
						}
					}
				}
				mut ref_rows := [][]f64{}
				mut ref_vocab := 0
				if kld_ref_path.len > 0 {
					ref_ids, rv, rr := truth.read_kld_ref_bin(kld_ref_path) or {
						eprintln('[engine-synthesis] --kld cannot read --ref ${kld_ref_path}: ${err}')
						exit(1)
					}
					ref_vocab = rv
					ref_rows = rr.clone()
					if eval_ids.len == 0 && ref_ids.len >= 2 {
						eval_ids = ref_ids.clone()
					}
				}
				if eval_ids.len < 2 {
					eprintln('[engine-synthesis] --kld requires >= 2 tokens from --corpus or tokenizer.json')
					exit(1)
				}
				vocab_sz := if manifest.cfg.vocab_size > 0 { manifest.cfg.vocab_size } else { 151936 }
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
				for pos := 0; pos + 1 < eval_ids.len; pos++ {
					target := eval_ids[pos + 1]
					res := qm.forward_step(model.ForwardBatch{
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
						base_rows << truth.log_softmax_f64(res.candidate_logits)
					}
					ref_lp := if pos < ref_rows.len { ref_rows[pos] } else { []f64{} }
					acc.observe_logits_f32(res.candidate_logits, target, ref_lp)
				}
				if kld_base_out.len > 0 {
					truth.write_kld_ref_bin(kld_base_out, eval_ids, vocab_sz, base_rows) or {
						eprintln('[engine-synthesis] --kld failed to write --kld-base ${kld_base_out}: ${err}')
						exit(1)
					}
					println('[kld] wrote reference logprobs (${base_rows.len} rows x ${vocab_sz} vocab) -> ${kld_base_out}')
				}
				rep := acc.finalize()
				println('[kld] tokens=${rep.tokens} nll=${rep.nll:.4f} ppl=${rep.ppl:.4f} ref_ppl=${rep.ref_ppl:.4f} delta_ppl=${rep.delta_ppl:.6f} top1=${rep.top1_match:.4f} top5=${rep.top5_match:.4f} kld_mean=${rep.kld_mean:.6f} kld_median=${rep.kld_median:.6f} kld_p95=${rep.kld_p95:.6f} kld_max=${rep.kld_max:.6f} kld_sym=${rep.kld_sym_mean:.6f}')
			}
		}
		else {
			snap := store.snapshot()
			if snap.deterministic {
				cuda.set_deterministic_mode(true)
			}
			if !opts.dry_run && snap.loop_passes > 1 && snap.loop_overlay_path.len > 0
				&& !os.exists(snap.loop_overlay_path) {
				eprintln('[engine-synthesis] loop_overlay_path does not exist: ${snap.loop_overlay_path} (required for loop_passes=${snap.loop_passes})')
				exit(2)
			}
			if snap.model_dir.len > 0 {
				gen_cfg := tokenizer.load_generation_config(snap.model_dir)
				if gen_cfg.eos_token_ids.len > 0 {
					println('[engine-synthesis] generation_config.json eos_token_ids=${gen_cfg.eos_token_ids}')
				}
			}
			mut qmodel_opt := ?model.Qwen4ExpModel(none)
			mut is_embed_only := false
			mut manifest_opt := ?loader.ModelManifest(none)
			if snap.model_dir.len > 0 {
				manifest := loader.load_model_manifest(snap.model_dir) or {
					eprintln('[engine-synthesis] manifest error: ${err}')
					exit(1)
				}
				is_embed_only = is_embedding_only_model(manifest.cfg)
				manifest_opt = manifest
			}
			mut total_kv_toks := config.total_context_tokens(snap)
			mut vram_gib := f64(0.0)
			if manifest := manifest_opt {
				if is_embed_only {
					opts.model = unsafe { nil }
					println('[engine-synthesis] embedding-only model (${manifest.cfg.model_type}); skipping Qwen4/KV GPU arena allocation')
				} else {
					vram_gib = probe_vram_gib(snap.model_dir, !opts.dry_run)
					mut qm := model.build_qwen4_exp(snap, manifest, vram_gib) or {
						eprintln('[engine-synthesis] model build error: ${err}')
						exit(1)
					}
					qm.init_device_arenas(opts.dry_run) or {
						eprintln('[engine-synthesis] arena init error: ${err}')
						exit(1)
					}
					n_loaded := qm.load_weights(opts.dry_run) or {
						eprintln('[engine-synthesis] weight load error: ${err}')
						exit(1)
					}
					if snap.lora_spec.len > 0 || snap.abl_proj_path.len > 0 {
						ls := model.load_lora_stack(snap.lora_spec, snap.abl_proj_path, opts.dry_run) or {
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
						mut df := model.load_dflash_drafter(dflash_dir, false) or {
							eprintln('[engine-synthesis] dflash drafter load error: ${err}')
							exit(1)
						}
						df.load_gpu_weights(opts.dry_run) or {
							eprintln('[engine-synthesis] dflash GPU weight load error: ${err}')
							exit(1)
						}
						qm.dflash = df
						println('[engine-synthesis] attached ${df.cfg.kind} drafter (layers=${df.cfg.num_hidden_layers}, block=${df.cfg.block_size}, gpu=${df.gpu_ready})')
					}
					if snap.prefix_wait_ms > 0 || snap.cjk_head_block || snap.gdn_state_fp8s_mode > 0 {
						println('[engine-synthesis] runtime options: prefix_wait_ms=${snap.prefix_wait_ms} cjk_head_block=${snap.cjk_head_block} gdn_fp8s_mode=${snap.gdn_state_fp8s_mode} fp32_mask=0x${snap.gdn_state_fp32_mask:x}')
					}
					if snap.warmup && !opts.dry_run && cuda.is_cuda_enabled() {
						warm_shapes := run_boot_warmup(mut qm, snap) or {
							eprintln('[engine-synthesis] ${err}')
							exit(1)
						}
						println('[engine-synthesis] boot warmup OK (${warm_shapes} shapes warmed, graphs=${snap.graph_buckets.len > 0})')
					}
					if qm.cfg.total_kv_tokens > 0 && qm.cfg.total_kv_tokens < total_kv_toks {
						total_kv_toks = qm.cfg.total_kv_tokens
						eff_max_seq := if total_kv_toks < i64(snap.max_seq_len) {
							int(total_kv_toks)
						} else {
							snap.max_seq_len
						}
						_ = store.reallocate_capacity(snap.max_batch_size, eff_max_seq, total_kv_toks) or { snap }
					}
					qmodel_opt = qm
					if mut qref := qmodel_opt {
						opts.model = &qref
						n_pages_log := if snap.page_size > 0 {
							int((total_kv_toks + i64(snap.page_size) - 1) / i64(snap.page_size))
						} else {
							1024
						}
						println('[engine-synthesis] loaded ${n_loaded} tensors (${qref.layers.len} layers, gdn=${qref.gdn_layers.len}, qsa=${qref.qsa_layers.len}, kv_pages=${n_pages_log}, vram=${vram_gib:.1f} GiB)')
					}
				}
			}
			num_pages := if is_embed_only {
				1
			} else if snap.model_dir.len > 0 && snap.page_size > 0 {
				int((total_kv_toks + i64(snap.page_size) - 1) / i64(snap.page_size))
			} else {
				1024
			}
			mut pt := kv.new_page_table(num_pages, snap.page_size, !is_embed_only && snap.sealkv_enabled, !is_embed_only && snap.xpool_reclaim)
			pt.configure_runtime_knobs(snap.kv_codec, snap.nvfp4_fast_q, snap.nvfp4_fast_dq, snap.dual_stream_dma, snap.kva_split_layer, snap.prefill_head_alias, snap.photon_enabled)
			if !is_embed_only && (snap.kv_resident_tokens > 0 || snap.sysmem_kv_mb > 0) {
				pt.configure_host_kv(snap.kv_resident_tokens, snap.sysmem_kv_mb)
			}
			if !is_embed_only && snap.sysmem_recurrent_mb > 0 {
				pt.configure_host_chats(snap.sysmem_recurrent_mb)
			}
			defer {
				pt.close_pools()
				if mut qref := qmodel_opt {
					qref.close()
				}
			}
			C.signal(C.SIGPIPE, voidptr(1))
			os.signal_opt(.int, on_shutdown_signal) or {}
			os.signal_opt(.term, on_shutdown_signal) or {}
			mut handler := server.new_handler(mut store, mut pt, opts)
			if snap.disk_tier_path.len > 0 && (snap.disk_cache_mb > 0 || snap.disk_tier_limit_gb > 0) {
				vol_probe := storage.probe_volume(snap.disk_tier_path)
				handler.disk.set_o_direct(vol_probe.o_direct_supported)
				lock_ok := handler.disk.try_acquire_process_lock() or {
					eprintln('[engine-synthesis] DiskTier lock warning: ${err}')
					false
				}
				println('[engine-synthesis] DiskTier dir=${snap.disk_tier_path} o_direct=${vol_probe.o_direct_supported} qd=${vol_probe.recommended_queue_depth} lock=${lock_ok} read_bw=${vol_probe.read_bw_mb_s:.0f}MB/s')
			}
			mut handler_ptr := &handler
			bind_addr := '${opts.host}:${snap.port}'
			mut listener := if opts.host == '0.0.0.0' || opts.host == '::' || opts.host == '' {
				net.listen_tcp(.ip6, '[::]:${snap.port}', dualstack: true) or {
					net.listen_tcp(.ip, '0.0.0.0:${snap.port}') or {
						eprintln('[engine-synthesis] server listen error: ${err}')
						exit(1)
					}
				}
			} else if opts.host.contains(':') {
				net.listen_tcp(.ip6, '[${opts.host}]:${snap.port}', dualstack: true) or {
					eprintln('[engine-synthesis] server listen error: ${err}')
					exit(1)
				}
			} else {
				net.listen_tcp(.ip, bind_addr) or {
					eprintln('[engine-synthesis] server listen error: ${err}')
					exit(1)
				}
			}
			listener.set_accept_timeout(250 * time.millisecond)
			conn_sem := chan bool{cap: 512}
			mut gpu_health := substrate.new_gpu_health_probe(snap.gpu_health_interval_s, snap.stall_sentinel_s,
				snap.exit_if_gpu_dead, snap.fault_log_path)
			mut req_logger := substrate.new_request_logger(snap.request_log_path, i64(snap.request_log_max_mb) * 1024 * 1024,
				5)
			ext_chain := substrate.new_request_extension_chain()
			substrate.validate_tls_config(substrate.TlsConfig{
				cert_path: snap.tls_cert_path
				key_path:  snap.tls_key_path
			}) or {
				eprintln('[engine-synthesis] TLS config error: ${err}')
				exit(2)
			}
			token_store := substrate.new_hot_token_store(snap.api_key, snap.metrics_token)
			cidr_rules := substrate.parse_cidr_list(snap.allowed_cidrs) or {
				eprintln('[engine-synthesis] --allowed-cidrs error: ${err}')
				exit(2)
			}
			mut lifeline := substrate.new_lifeline_watchdog(snap.lifeline_ppid)
			ui_manifest := substrate.render_playground_manifest(substrate.UiBundleConfig{
				locale:       snap.ui_locale
				served_model: snap.served_name
			})
			_ = ui_manifest
			if req_logger.enabled() {
				req_logger.log_entry(substrate.RequestLogEntry{
					request_id: 'boot'
					method:     'LIFECYCLE'
					path:       '/boot'
					status:     200
				}) or {}
			}
			println('[engine-synthesis] HTTP server listening on ${bind_addr} (served=${snap.served_name}, cache_mode=${opts.cache_mode}, profile=${snap.prefill_profile}, demo_tiny=${snap.demo_tiny}, auth=${opts.api_key.len > 0}, metrics_auth=${token_store.metrics_token_hash.len > 0}, cidrs=${cidr_rules.len}, otlp=${snap.otlp_endpoint.len > 0}, chunked_sse=true)')
			for !shutdown_requested() {
				mut conn := listener.accept() or {
					if err.code() == net.err_timed_out_code {
						_ = gpu_health.tick_if_due(time.now().unix_nano())
						if gpu_health.should_exit_on_dead() {
							gpu_health.exit_if_gpu_dead(86)
						}
						if snap.lifeline_ppid > 1 && !lifeline.check_parent_alive(os.getppid()) {
							eprintln('[engine-synthesis] parent lifeline lost (ppid=${snap.lifeline_ppid}); exiting')
							break
						}
						continue
					}
					if shutdown_requested() {
						break
					}
					eprintln('[engine-synthesis] accept() failed: ${err}')
					continue
				}
				gpu_health.record_activity()
				mut rctx := substrate.RequestContext{
					request_id: '${time.now().unix_nano()}'
					path:       '/tcp'
					model:      snap.served_name
				}
				if !ext_chain.run_start(mut rctx) {
					_ = conn.write_string('HTTP/1.1 ${rctx.reject_status} Forbidden\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{"error":"${rctx.reject_reason}"}') or { 0 }
					conn.close() or {}
					continue
				}
				mut admitted := false
				select {
					conn_sem <- true {
						admitted = true
					}
					else {
						admitted = false
					}
				}
				if !admitted {
					_ = conn.write_string('HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 43\r\nConnection: close\r\n\r\n{"error":"server connection limit reached"}') or { 0 }
					conn.close() or {}
					ext_chain.run_complete(rctx, 503, 0.0)
					continue
				}
				ext_chain.run_complete(rctx, 200, 0.0)
				spawn serve_tcp_conn_bounded(mut handler_ptr, mut conn, conn_sem)
			}
			println('[engine-synthesis] shutdown signal received; draining and closing resources')
			listener.close() or {}
			if handler.owner != unsafe { nil } {
				handler.owner.stop()
			}
			_ = handler.sched.persist_long_lived_on_shutdown(2)
			_ = handler.sched.flush_pending_disk_persistence(0)
			flushed_ram := handler.pt.flush_ram_to_disk()
			if flushed_ram > 0 {
				println('[engine-synthesis] flushed ${flushed_ram} RAM KV pages to disk tier')
			}
			_ = handler.disk.flush_on_unload()
			handler.disk.release_process_lock()
			handler.disk.close_all()
			handler.store.close()
			if req_logger.enabled() {
				req_logger.log_entry(substrate.RequestLogEntry{
					request_id: 'shutdown'
					method:     'LIFECYCLE'
					path:       '/shutdown'
					status:     200
				}) or {}
			}
			if snap.usage_json_path.len > 0 {
				substrate.persist_usage_json(snap.usage_json_path, substrate.UsageLedger{}) or {}
			}
			if snap.ledger_path.len > 0 {
				substrate.append_ledger_jsonl(snap.ledger_path, substrate.LedgerEntry{
					run_id:  'shutdown'
					commit:  'runtime'
					regime:  snap.prefill_profile
					metric:  'uptime_s'
					value:   0.0
					passed:  true
					ts_unix: time.now().unix()
				}) or {}
			}
			if snap.drop_cache_on_exit && snap.model_dir.len > 0 {
				drop_rep := substrate.drop_model_dir_page_cache(snap.model_dir)
				println('[engine-synthesis] dropped OS page cache on exit: files=${drop_rep.files_dropped} bytes=${drop_rep.bytes_dropped} errors=${drop_rep.errors}')
			}
		}
	}
}
