module main

import config
import draft
import kv
import loader
import model
import os
import planner
import server
import tokenizer
import truth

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

fn parse_buckets(raw string) []int {
	mut out := []int{}
	for part in raw.split(',') {
		n := part.trim_space().int()
		if n > 0 {
			out << n
		}
	}
	return out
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
	if v := env_first(['EXL3_MODEL_PATH', 'MODEL_PATH', 'EXL3_MODEL_DIR']) {
		cfg.model_dir = v
	}
	if v := env_first(['EXL3_SERVED_NAME']) {
		cfg.served_name = v
	}
	if v := env_first(['EXL3_PORT', 'QWEN_EXL3_PORT', 'PORT']) {
		p := v.int()
		if p > 0 {
			cfg.port = p
		}
	}
	if v := env_first(['EXL3_HOST', 'HOST']) {
		opts.host = v
	}
	if v := env_first(['EXL3_API_KEY', 'API_KEY']) {
		cfg.api_key = v
		opts.api_key = v
	}
	if v := env_first(['EXL3_MAX_BATCH_SIZE', 'MAX_BATCH_SIZE']) {
		n := v.int()
		if n > 0 {
			cfg.max_batch_size = n
			cfg.contexts = n
		}
	}
	if v := env_first(['EXL3_MAX_SEQ', 'MAX_SEQ_LEN', 'CONTEXT_SIZE']) {
		n := v.int()
		if n > 0 {
			cfg.max_seq_len = n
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
		opts.cache_mode = v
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
			parsed := parse_buckets(v)
			if parsed.len > 0 {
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
	if v := env_first(['EXL3_DRAFT_TOKENS']) {
		n := v.int()
		if n > 0 {
			cfg.draft_tokens = n
		}
	}
	if v := env_first(['EXL3_HYBRID_TOKENS']) {
		n := v.int()
		if n > 0 {
			cfg.hybrid_tokens = n
		}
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
	if v := env_first(['EXL3_DISK_TIER_PATH']) {
		cfg.disk_tier_path = v
	}
	if v := env_first(['GS_ENABLE']) {
		if !parse_env_bool(v) {
			cfg.gs_mmap_enabled = false
			cfg.gs_mmap_path = ''
		}
	}
	if v := env_first(['DRY_RUN']) {
		if parse_env_bool(v) {
			opts.dry_run = true
		}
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
	println('Options:')
	println('  --model-dir PATH   Model directory containing config.json / tokenizer.json')
	println('  --served-name NAME Served model id (default: engine-synthesis)')
	println('  --host ADDR        Bind address (default: 0.0.0.0)')
	println('  --port PORT        HTTP listen port (default: 8888)')
	println('  --api-key KEY      Optional Bearer token for HTTP API auth')
	println('  --max-batch-size N Max concurrent batch size (default: 6)')
	println('  --max-seq-len N    Max sequence length (default: 393216)')
	println('  --cache-mode MODE  KV cache mode (NVFP4, FP16, etc.)')
	println('  --loop-passes N    Recurrent loop pass count (T=1/T=2+)')
	println('  --dry-run          Resolve config + env + plan without starting server')
}

fn print_dry_run(cfg config.RuntimeConfig, opts server.ServerOptions, mode string) {
	println('[dry-run] mode=${mode} host=${opts.host} port=${cfg.port} served=${cfg.served_name} cache_mode=${opts.cache_mode} auth=${opts.api_key.len > 0}')
	println('[dry-run] model_dir=${cfg.model_dir} batch=${cfg.max_batch_size} seq=${cfg.max_seq_len} loop_passes=${cfg.loop_passes} buckets=${cfg.graph_buckets}')
	println('[dry-run] sealkv=${cfg.sealkv_enabled} gdn_staged=${cfg.gdn_staged} xpool=${cfg.xpool_reclaim} cow=${cfg.cow_snapshots} ple_hot=${cfg.ple_hot_rows} ple_markov=${cfg.ple_markov_pref} moe_topk=${cfg.moe_conf_topk}')
	println('[dry-run] replay_max=${cfg.replay_max_tokens} relax_veto=${cfg.replay_relax_veto} skip_mtp=${cfg.replay_skip_mtp} batch_cap=${cfg.replay_batch_cap} ramp_cap=${cfg.replay_ramp_cap} gs_mmap=${cfg.gs_mmap_path}')
	rep := planner.compute_plan(cfg, 95.6, 1792.0)
	planner.print_plan(rep, cfg)
}

fn main() {
	args := os.args[1..]
	mut cfg := config.RuntimeConfig{}
	mut opts := server.ServerOptions{}
	apply_env_overrides(mut cfg, mut opts)
	mut mode := 'serve'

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
			'--serve' {
				mode = 'serve'
			}
			'--dry-run' {
				opts.dry_run = true
			}
			'--model-dir' {
				if has_eq {
					cfg.model_dir = eq_val
				} else if i + 1 < args.len {
					i++
					cfg.model_dir = args[i]
				}
			}
			'--served-name' {
				if has_eq {
					cfg.served_name = eq_val
				} else if i + 1 < args.len {
					i++
					cfg.served_name = args[i]
				}
			}
			'--host' {
				if has_eq {
					opts.host = eq_val
				} else if i + 1 < args.len {
					i++
					opts.host = args[i]
				}
			}
			'--port' {
				val := if has_eq {
					eq_val
				} else if i + 1 < args.len {
					i++
					args[i]
				} else {
					''
				}
				if val.int() > 0 {
					cfg.port = val.int()
				}
			}
			'--api-key' {
				val := if has_eq {
					eq_val
				} else if i + 1 < args.len {
					i++
					args[i]
				} else {
					''
				}
				cfg.api_key = val
				opts.api_key = val
			}
			'--max-batch-size' {
				val := if has_eq {
					eq_val
				} else if i + 1 < args.len {
					i++
					args[i]
				} else {
					''
				}
				if val.int() > 0 {
					cfg.max_batch_size = val.int()
					cfg.contexts = val.int()
				}
			}
			'--max-seq-len' {
				val := if has_eq {
					eq_val
				} else if i + 1 < args.len {
					i++
					args[i]
				} else {
					''
				}
				if val.int() > 0 {
					cfg.max_seq_len = val.int()
				}
			}
			'--cache-mode' {
				if has_eq {
					opts.cache_mode = eq_val
				} else if i + 1 < args.len {
					i++
					opts.cache_mode = args[i]
				}
			}
			'--loop-passes' {
				val := if has_eq {
					eq_val
				} else if i + 1 < args.len {
					i++
					args[i]
				} else {
					''
				}
				if val.int() > 0 {
					cfg.loop_passes = val.int()
				}
			}
			else {}
		}
	}

	mut store := config.new_config_store(cfg)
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
			rep := planner.compute_plan(store.snapshot(), 95.6, 1792.0)
			planner.print_plan(rep, store.snapshot())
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
			q := model.build_qwen4_exp(store.snapshot(), m, 95.6) or {
				eprintln('[engine-synthesis] model build error: ${err}')
				exit(1)
			}
			q.trace_layers()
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
			mmap_tmp := '/tmp/es_inspect_store.mmap'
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
		else {
			snap := store.snapshot()
			num_pages := if snap.model_dir.len > 0 && snap.page_size > 0 {
				(snap.max_batch_size * snap.max_seq_len + snap.page_size - 1) / snap.page_size
			} else {
				1024
			}
			mut pt := kv.new_page_table(num_pages, snap.page_size, snap.sealkv_enabled, snap.xpool_reclaim)
			mut qmodel_opt := ?model.Qwen4ExpModel(none)
			if snap.model_dir.len > 0 {
				manifest := loader.load_model_manifest(snap.model_dir) or {
					eprintln('[engine-synthesis] manifest error: ${err}')
					exit(1)
				}
				mut qm := model.build_qwen4_exp(snap, manifest, 95.6) or {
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
				qmodel_opt = qm
				if mut qref := qmodel_opt {
					opts.model = &qref
					println('[engine-synthesis] loaded ${n_loaded} tensors (${qref.layers.len} layers, gdn=${qref.gdn_layers.len}, qsa=${qref.qsa_layers.len}, kv_pages=${num_pages})')
				}
			}
			defer {
				if mut qref := qmodel_opt {
					qref.close()
				}
			}
			server.start_server_with_opts(mut store, mut pt, opts) or {
				eprintln('[engine-synthesis] server error: ${err}')
				exit(1)
			}
		}
	}
}
