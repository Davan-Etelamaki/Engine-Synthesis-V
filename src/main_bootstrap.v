module main

import config
import cuda
import diffusion
import json2
import kv
import loader
import media
import model
import net
import os
import server
import storage
import substrate
import sync
import time
import tokenizer
import truth

#include <signal.h>

fn C.signal(int, voidptr) voidptr

struct RequestAuditExtension {
mut:
	logger &substrate.RotatingRequestLogger = unsafe { nil }
}

fn (_ RequestAuditExtension) name() string {
	return 'request_audit'
}

fn (_ RequestAuditExtension) on_request_start(mut ctx substrate.RequestContext) bool {
	_ = ctx
	return true
}

fn (e RequestAuditExtension) on_request_complete(ctx substrate.RequestContext, status int, latency_ms f64) {
	mut lg := e.logger
	if lg != unsafe { nil } && lg.enabled() {
		lg.log_entry(substrate.RequestLogEntry{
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

fn run_verify_mtp_mode(snap config.RuntimeConfig) {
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
	tekken_path := os.join_path(snap.model_dir, 'tekken.json')
	mut prompt_ids := []u32{}
	if os.is_file(tok_path) || os.is_file(tekken_path) {
		mut tok := tokenizer.load_bpe_tokenizer(snap.model_dir) or {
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

fn run_conformance_mode(cfg config.RuntimeConfig) {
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
		tekken_path := os.join_path(cfg.model_dir, 'tekken.json')
		if os.is_file(tok_path) || os.is_file(tekken_path) {
			mut tok := tokenizer.load_bpe_tokenizer(cfg.model_dir) or {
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
		if cuda.is_cuda_enabled() && os.is_file(os.join_path(cfg.model_dir, 'model_index.json')) {
			arch := diffusion.detect_diffusion_arch(cfg.model_dir) or {
				eprintln('[engine-synthesis] diffusion arch detect error: ${err}')
				exit(1)
			}
			stream := cuda.stream_create_non_blocking()
			if stream == unsafe { nil } {
				eprintln('[engine-synthesis] failed to create CUDA stream for diffusion diagnostic')
				exit(1)
			}
			defer {
				cuda.stream_destroy(stream)
			}
			mut eng := diffusion.new_diffusion_engine(diffusion.DiffusionEngineConfig{})
			loaded := eng.run_gpu_stage_diagnostic(diffusion.GpuStageDiagnosticParams{
				model_name:      os.base(cfg.model_dir)
				arch:            arch
				checkpoint_path: cfg.model_dir
				run_stage:       false
				stream:          stream
			}) or {
				eprintln('[engine-synthesis] diffusion GPU diagnostic error: ${err}')
				exit(1)
			}
			println('[conformance] PASS diffusion_gpu_weights (arch=${arch.str()}, loaded_bytes=${loaded})')
		}
	}
	if !all_ok {
		exit(1)
	}
}

fn run_kld_mode(snap config.RuntimeConfig, dry_run bool, kld_corpus_path string, kld_base_out string, kld_ref_path string) {
	if snap.deterministic {
		cuda.set_deterministic_mode(true)
	}
	mut acc := truth.KldDetailedAccumulator{}
	if snap.model_dir.len == 0 || dry_run || !cuda.is_cuda_enabled() {
		// Deterministic CPU/dry-run KLD self-check when no live GPU model is active.
		synth_logits := [f32(2.0), 0.5, -0.5, -1.0]
		ref_lp := truth.log_softmax_f64(synth_logits)
		acc.observe_logits_f32(synth_logits, u32(0), ref_lp)
		rep := acc.finalize()
		println('[kld] mode=dry_run tokens=${rep.tokens} nll=${rep.nll:.4f} ppl=${rep.ppl:.4f} delta_ppl=${rep.delta_ppl:.6f} top1=${rep.top1_match:.4f} top5=${rep.top5_match:.4f} kld_mean=${rep.kld_mean:.6f} kld_median=${rep.kld_median:.6f} kld_p95=${rep.kld_p95:.6f} kld_max=${rep.kld_max:.6f} kld_sym=${rep.kld_sym_mean:.6f}')
		return
	}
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
	tekken_path := os.join_path(snap.model_dir, 'tekken.json')
	mut eval_ids := []u32{}
	if os.is_file(tok_path) || os.is_file(tekken_path) {
		if mut tok := tokenizer.load_bpe_tokenizer(snap.model_dir) {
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

fn run_serve_mode(mut store config.ConfigStore, mut opts server.ServerOptions, sopt ServeBootstrapOptions) {
	mut snap := store.snapshot()
	if snap.deterministic {
		cuda.set_deterministic_mode(true)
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
	mut qmodel_opt := ?model.Qwen4ExpModel(none)
	mut is_embed_only := false
	mut manifest_opt := ?loader.ModelManifest(none)
	if snap.model_dir.len > 0 && !sopt.img_only {
		manifest := loader.load_model_manifest(snap.model_dir) or {
			eprintln('[engine-synthesis] manifest error: ${err}')
			exit(1)
		}
		is_embed_only = is_embedding_only_model(manifest.cfg)
		manifest_opt = manifest
	}
	mut total_kv_toks := config.total_context_tokens(snap)
	mut vram_gib := f64(0.0)
	mut loaded_tensors := 0
	mut loaded_layers := 0
	mut loaded_gdn := 0
	mut loaded_qsa := 0
	server.configure_structured_log(sopt.log_format, sopt.log_level)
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
					snap
				}
			}
			qmodel_opt = qm
			if mut qref := qmodel_opt {
				opts.model = &qref
				loaded_tensors = n_loaded
				loaded_layers = qref.layers.len
				loaded_gdn = qref.gdn_layers.len
				loaded_qsa = qref.qsa_layers.len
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
	mut pt := kv.new_page_table(num_pages, snap.page_size, !is_embed_only && snap.sealkv_enabled,
		!is_embed_only && snap.xpool_reclaim)
	pt.configure_runtime_knobs(snap.kv_codec, snap.dual_stream_dma, snap.kva_split_layer,
		snap.prefill_head_alias, snap.photon_enabled)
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
	os.signal_opt(.int, on_shutdown_signal) or {
		eprintln('[engine-synthesis] warning: failed to register SIGINT handler: ${err}')
	}
	os.signal_opt(.term, on_shutdown_signal) or {
		eprintln('[engine-synthesis] warning: failed to register SIGTERM handler: ${err}')
	}
	token_store, cidr_rules, trusted_proxies := validate_and_build_security_opts(snap)
	mut gpu_health := substrate.new_gpu_health_probe(snap.gpu_health_interval_s,
		snap.stall_sentinel_s, snap.exit_if_gpu_dead, snap.fault_log_path)
	mut req_logger := substrate.new_request_logger(snap.request_log_path,
		i64(snap.request_log_max_mb) * 1024 * 1024, 5)
	opts.token_store = token_store
	opts.cidr_rules = cidr_rules
	opts.trusted_proxies = trusted_proxies
	opts.gpu_health = gpu_health
	opts.req_logger = req_logger
	mut handler := server.new_handler(mut store, mut pt, opts)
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
	mut img_eng_opt := ?diffusion.DiffusionEngine(none)
	if sopt.img_enabled {
		mut ie := diffusion.new_diffusion_engine(diffusion.DiffusionEngineConfig{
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
		if sopt.img_models_dir.len > 0 || sopt.img_lora_dir.len > 0 || sopt.img_emb_dir.len > 0
			|| sopt.img_cn_dir.len > 0 {
			_ = ie.refresh_assets() or {
				eprintln('[engine-synthesis] image asset discovery warning: ${err}')
				diffusion.AssetRefreshReport{}
			}
		}
		img_eng_opt = ie
		if mut ieref := img_eng_opt {
			server.configure_image_engine(mut ieref)
			server.configure_image_asset_dirs(sopt.img_models_dir, sopt.img_lora_dir,
				sopt.img_emb_dir, sopt.img_cn_dir)
		}
		println('[engine-synthesis] image engine enabled (only=${sopt.img_only}, models_dir=${sopt.img_models_dir}, lora_cache_mb=${sopt.img_lora_mb}, cn_cache_mb=${sopt.img_cn_mb})')
	}
	defer {
		server.clear_image_engine()
	}
	pa_url := if sopt.pa_url.len > 0 {
		sopt.pa_url
	} else {
		bootstrap_flag_or_env('--prompt-assist-url', 'ES_PROMPT_ASSIST_URL')
	}
	pa_model := if sopt.pa_model.len > 0 {
		sopt.pa_model
	} else {
		bootstrap_flag_or_env('--prompt-assist-model', 'ES_PROMPT_ASSIST_MODEL')
	}
	pa_key := if sopt.pa_key.len > 0 {
		sopt.pa_key
	} else {
		bootstrap_flag_or_env('--prompt-assist-api-key', 'ES_PROMPT_ASSIST_API_KEY')
	}
	if sopt.pa_key.len > 0 {
		eprintln('[engine-synthesis] warning: --prompt-assist-api-key passed via argv is visible in /proc; prefer ES_PROMPT_ASSIST_API_KEY env var')
	}
	if pa_key.len > 0 && pa_url.len == 0 {
		eprintln('[engine-synthesis] warning: prompt-assist API key is set without --prompt-assist-url; prompt assist remains disabled')
	}
	mut pa_allow_nets := if sopt.pa_allow_net.len > 0 {
		sopt.pa_allow_net
	} else {
		bootstrap_flag_or_env('--prompt-assist-allow-net', 'ES_PROMPT_ASSIST_ALLOW_NET')
	}
	env_allow_priv := os.getenv('ES_PROMPT_ASSIST_ALLOW_PRIVATE').trim_space().to_lower()
	allow_private := sopt.pa_allow_private || env_allow_priv in ['1', 'true', 'yes', 'on']
	if allow_private {
		priv_cidrs := server.build_private_egress_cidrs()
		pa_allow_nets = if pa_allow_nets.len > 0 {
			'${pa_allow_nets},${priv_cidrs}'
		} else {
			priv_cidrs
		}
	}
	if pa_url.len > 0 || pa_model.len > 0 {
		server.configure_prompt_assist_with_policy(pa_url, pa_model, pa_key, pa_allow_nets) or {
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
		handler.disk.set_o_direct(vol_probe.o_direct_supported)
		lock_ok := handler.disk.try_acquire_process_lock() or {
			eprintln('[engine-synthesis] DiskTier lock warning: ${err}')
			false
		}
		disk_tier_summary = 'disk=${snap.disk_tier_path}(o_direct=${vol_probe.o_direct_supported},qd=${vol_probe.recommended_queue_depth},lock=${lock_ok},${vol_probe.read_bw_mb_s:.0f}MB/s)'
	}
	mut handler_ptr := &handler
	bind_host_norm := opts.host.trim_space().to_lower()
	is_loopback := bind_host_norm in ['127.0.0.1', '::1', 'localhost']
	has_auth := opts.api_key.len > 0 || token_store.http_token_hash.len > 0
		|| opts.scoped_auth.is_configured()
		|| os.getenv('ESV_SCOPED_API_KEYS').trim_space().len > 0 || cidr_rules.len > 0
	allow_unauth := os.getenv('ESV_ALLOW_UNAUTHENTICATED').trim_space() == '1'
	if !is_loopback && !has_auth && !allow_unauth {
		eprintln('[engine-synthesis] security error: refusing non-loopback bind (${opts.host}) without auth (configure --api-key/ESV_API_KEY, ESV_SCOPED_API_KEYS, or --allowed-cidrs, bind to 127.0.0.1/::1/localhost, or set ESV_ALLOW_UNAUTHENTICATED=1 for local dev/test)')
		exit(2)
	}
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
	mut conn_wg := sync.new_waitgroup()
	mut keep_awake := substrate.KeepAwakeGuard{}
	keep_awake.acquire('serving')
	defer {
		keep_awake.release()
	}
	mut ext_chain := substrate.new_request_extension_chain()
	ext_chain.register(RequestAuditExtension{
		logger: req_logger
	})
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
		}) or {
			eprintln('[engine-synthesis] warning: boot request log failed: ${err}')
		}
	}
	model_summary := if loaded_tensors > 0 {
		'${loaded_tensors} tensors (${loaded_layers} layers, gdn=${loaded_gdn}, qsa=${loaded_qsa})'
	} else if is_embed_only {
		'embedding-only'
	} else {
		'synthetic/unloaded'
	}
	prefix_tiers_summary := 'ram=${snap.sysmem_kv_mb}MiB, rec=${snap.sysmem_recurrent_mb}MiB, ${disk_tier_summary}'
	println('[engine-synthesis] Ready')
	println('  Listen   : http://${bind_addr} (served=${snap.served_name}, auth=${opts.api_key.len > 0}, metrics_auth=${token_store.metrics_token_hash.len > 0}, cidrs=${cidr_rules.len}, otlp=${snap.otlp_endpoint.len > 0}, chunked_sse=true, log=${sopt.log_format}/${sopt.log_level})')
	println('  Model    : ${model_summary}')
	println('  VRAM     : ${vram_gib:.1f} GiB (cache_mode=${opts.cache_mode}, kv_codec=${snap.kv_codec}, kv_pages=${num_pages})')
	println('  Capacity : batch=${snap.max_batch_size}, max_seq=${snap.max_seq_len}, total_kv=${total_kv_toks}, profile=${snap.prefill_profile}, demo_tiny=${snap.demo_tiny}')
	println('  Accel    : draft=${snap.draft_mode}(k=${snap.draft_tokens}), graphs=${snap.graph_buckets.len}, prefix_tiers=[${prefix_tiers_summary}]')
	for !shutdown_requested() {
		if !check_serve_watchdogs(mut gpu_health, mut lifeline, snap.lifeline_ppid) {
			break
		}
		mut conn := listener.accept() or {
			if err.code() == net.err_timed_out_code {
				continue
			}
			if shutdown_requested() {
				break
			}
			eprintln('[engine-synthesis] accept() failed: ${err}')
			continue
		}
		peer_ip := conn.peer_ip() or { '' }
		if cidr_rules.len > 0 && !substrate.cidr_allows_ip(cidr_rules, peer_ip) {
			deny_body := '{"error":"client IP not allowed"}'
			_ = conn.write_string('HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: ${deny_body.len}\r\nConnection: close\r\n\r\n${deny_body}') or {
				eprintln('[engine-synthesis] warning: 403 write failed: ${err}')
				0
			}
			conn.close() or {
				eprintln('[engine-synthesis] warning: denied conn close failed: ${err}')
			}
			continue
		}
		mut rctx := substrate.RequestContext{
			request_id: '${time.now().unix_nano()}'
			path:       '/tcp'
			model:      snap.served_name
		}
		if !ext_chain.run_start(mut rctx) {
			rej_body := '{"error":${json2.encode(rctx.reject_reason)}}'
			_ = conn.write_string('HTTP/1.1 ${rctx.reject_status} Forbidden\r\nContent-Type: application/json\r\nContent-Length: ${rej_body.len}\r\nConnection: close\r\n\r\n${rej_body}') or {
				eprintln('[engine-synthesis] warning: reject write failed: ${err}')
				0
			}
			conn.close() or {
				eprintln('[engine-synthesis] warning: rejected conn close failed: ${err}')
			}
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
			busy_body := '{"error":"server connection limit reached"}'
			_ = conn.write_string('HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: ${busy_body.len}\r\nConnection: close\r\n\r\n${busy_body}') or {
				eprintln('[engine-synthesis] warning: 503 write failed: ${err}')
				0
			}
			conn.close() or {
				eprintln('[engine-synthesis] warning: busy conn close failed: ${err}')
			}
			ext_chain.run_complete(rctx, 503, 0.0)
			continue
		}
		ext_chain.run_complete(rctx, 200, 0.0)
		conn_wg.add(1)
		spawn serve_tcp_conn_bounded_wg(mut handler_ptr, mut conn, conn_sem, mut conn_wg)
	}
	println('[engine-synthesis] shutdown signal received; draining and closing resources')
	listener.close() or {
		eprintln('[engine-synthesis] warning: listener close failed: ${err}')
	}
	println('[engine-synthesis] shutdown: listener closed')
	server.request_image_gen_interrupt()
	signaled_conns := handler.shutdown_active_conns()
	println('[engine-synthesis] shutdown: active conns signaled (${signaled_conns})')
	conn_wg.wait()
	println('[engine-synthesis] shutdown: conn_wg drained')
	if handler.owner != unsafe { nil } {
		handler.owner.stop()
		println('[engine-synthesis] shutdown: owner stopped')
	}
	handler.close_resources()
	println('[engine-synthesis] shutdown: resources closed')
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
		}) or {
			eprintln('[engine-synthesis] warning: shutdown request log failed: ${err}')
		}
	}
	if snap.usage_json_path.len > 0 {
		handler.metrics.mu.@lock()
		usage_out := substrate.UsageLedger{
			prompt_tokens:     handler.metrics.prompt_tokens_total
			completion_tokens: handler.metrics.completion_tokens_total
			requests:          handler.metrics.requests_total
		}
		handler.metrics.mu.unlock()
		substrate.persist_usage_json(snap.usage_json_path, usage_out) or {
			eprintln('[engine-synthesis] warning: usage ledger persist failed: ${err}')
		}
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
		}) or {
			eprintln('[engine-synthesis] warning: ledger append failed: ${err}')
		}
	}
	if snap.drop_cache_on_exit && snap.model_dir.len > 0 {
		drop_rep := substrate.drop_model_dir_page_cache(snap.model_dir)
		println('[engine-synthesis] dropped OS page cache on exit: files=${drop_rep.files_dropped} bytes=${drop_rep.bytes_dropped} errors=${drop_rep.errors}')
	}
	println('[engine-synthesis] shutdown: done')
}
