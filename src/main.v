module main

import cognition.parser as cog_parser
import config
import contracts
import es_cli
import kv.codecs
import loader.runtime
import media
import model.cpu
import model.qwen4.infra
import os
import planner
import server.http as srv_http
import server.image_agent
import server.image_routes
import server.infra as srv_infra
import server.security
import storage.csr_graph
import strconv
import strings
import sync.stdatomic
import sys
import tokenizer
import weight_reader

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

fn main_env_or_default(primary string, env_keys []string, fallback string) string {
	if primary.trim_space().len > 0 {
		return primary.trim_space()
	}
	for k in env_keys {
		v := os.getenv(k).trim_space()
		if v.len > 0 {
			return v
		}
	}
	return fallback
}

fn main_parse_env_int_range(env_key string, lo int, hi int, fallback int) int {
	raw := os.getenv(env_key).trim_space()
	if raw.len == 0 {
		return fallback
	}
	v := raw.int()
	if v >= lo && v <= hi {
		return v
	}
	return fallback
}

fn populate_server_env_opts(cfg &config.RuntimeConfig, mut opts srv_http.ServerOptions, log_format string, log_level string) {
	home_dir := os.getenv('HOME')
	no_proxy_env := os.getenv('NO_PROXY')
	eff_no_proxy := if no_proxy_env.len > 0 { no_proxy_env } else { os.getenv('no_proxy') }
	rl_raw := os.getenv('ESV_RATE_LIMIT_RPS').trim_space().i64()
	gen_to_raw := os.getenv_opt('ESV_IMAGE_GEN_TIMEOUT_MS') or { '' }
	gen_to_val := gen_to_raw.trim_space().i64()
	opts.auth_cfg = security.ServerAuthConfig{
		tenant_quotas_raw:           os.getenv('ESV_TENANT_QUOTAS')
		scoped_api_keys_raw:         os.getenv('ESV_SCOPED_API_KEYS')
		thinking_sig_key:            os.getenv('ES_THINKING_SIG_KEY').trim_space()
		ephemeral_compaction_secret: os.getenv('ESV_EPHEMERAL_COMPACTION_SECRET') == '1'
		home_dir:                    home_dir
	}
	raw_log_mode := os.getenv('ESV_STRUCTURED_LOG').trim_space().to_lower()
	opts.log_cfg = srv_infra.LogConfig{
		mode:   if raw_log_mode.len > 0 { raw_log_mode } else { 'auto' }
		format: if log_format.len > 0 { log_format } else { 'auto' }
		level:  if log_level.len > 0 { log_level } else { 'info' }
		is_tty: os.is_atty(2) != 0
	}
	opts.transport_cfg = srv_infra.TransportConfig{
		read_deadline_sec:  main_parse_env_int_range('ESV_READ_DEADLINE_SEC', 1, 300, 30)
		write_timeout_sec:  main_parse_env_int_range('ESV_WRITE_TIMEOUT_SEC', 1, 600, 30)
		sse_keepalive_sec:  main_parse_env_int_range('ESV_SSE_KEEPALIVE_SEC', 1, 120, 15)
		cors_origin:        os.getenv('ESV_CORS_ORIGIN').trim_space()
		prompt_lp_chunk_sz: main_parse_env_int_range('HQ_PROMPT_LOGPROBS_CHUNK', 1, 1024, 128)
		rate_limit_rps:     if rl_raw > 0 { rl_raw } else { i64(0) }
		draft_confidence:   os.getenv('DRAFT_CONFIDENCE')
	}
	opts.tool_cfg = srv_infra.ServerToolConfig{
		searxng_url:    main_env_or_default(cfg.searxng_url, ['SEARXNG_API_BASE', 'ESV_SEARXNG_URL', 'ES_SEARXNG_URL'], '')
		allowed_nets:   main_env_or_default(cfg.web_fetch_allowed_nets, ['WEB_FETCH_ALLOWED_NETS', 'ESV_WEB_FETCH_ALLOWED_NETS', 'ES_WEB_FETCH_ALLOWED_NETS'], '')
		obscura_bin:    main_env_or_default(cfg.obscura_bin, ['ESV_OBSCURA_BIN', 'ES_OBSCURA_BIN'], '')
		enable_obscura: os.getenv('ESV_ENABLE_OBSCURA').trim_space() == '1'
		home_dir:       home_dir
		tz:             os.getenv_opt('TZ') or { 'UTC' }
		no_proxy:       eff_no_proxy
	}
	opts.image_opts = image_routes.ImageWatchdogOptions{
		gen_timeout_ms: if gen_to_val > 0 && gen_to_val <= 600_000 { gen_to_val } else { i64(0) }
	}
	opts.skills_cfg = image_agent.AgentSkillsConfig{
		path:       os.getenv('ES_AGENT_SKILLS_PATH').trim_space()
		dir_sha256: os.getenv('ES_AGENT_SKILLS_DIR_SHA256').trim_space()
		home_dir:   home_dir
	}
	opts.sched_owner_mode = os.getenv('ESV_SCHED_OWNER').trim_space().to_lower()
	opts.tool_parser_hooks = srv_infra.ToolParserHooks{
		repair_tool_call_fn:         fn (tc contracts.ParsedToolCall, offered_tools []tokenizer.ChatTool, recent_history []string) srv_infra.ToolCallRepairResult {
			rep := cog_parser.repair_tool_call(cog_parser.ParsedToolCall{
				id:   tc.id
				name: tc.name
				args: tc.args.clone()
			}, offered_tools, recent_history)
			return srv_infra.ToolCallRepairResult{
				name:     rep.name
				args:     rep.args.clone()
				call_id:  rep.call_id
				repaired: rep.repaired
				reason:   rep.reason
			}
		}
		normalize_tool_args_json_fn:    cog_parser.normalize_tool_args_json
		recover_truncated_tool_call_fn: fn (raw string, offered []tokenizer.ChatTool, hist []string) srv_infra.ToolCallRecovery {
			rec, pos := cog_parser.recover_truncated_tool_call(raw, offered, hist)
			return srv_infra.ToolCallRecovery{
				call:    rec
				tag_pos: pos
			}
		}
	}
}

fn run_storage_csr_graph_search(query_vec []f32, raw_passages [][]u8, top_k int, dim int, embed_fn fn ([]int, [][]u8) ![][]f32) !srv_http.CsrSearchOutput {
	mut nodes := []contracts.CsrGraphNodeSpec{cap: raw_passages.len}
	for i in 0 .. raw_passages.len {
		mut nbs := []int{}
		if i > 0 {
			nbs << i - 1
		}
		if i + 1 < raw_passages.len {
			nbs << i + 1
		}
		if i + 2 < raw_passages.len {
			nbs << i + 2
		}
		nodes << contracts.CsrGraphNodeSpec{
			id:     i
			levels: [nbs]
		}
	}
	raw_graph := csr_graph.build_pruned_csr_graph(nodes, 0, dim)!
	graph, relayout := csr_graph.ldg_partition_and_relayout(&raw_graph, contracts.LdgPartitionConfig{})!
	savings_ratio := graph.storage_savings_ratio(4)
	mut relayout_passages := [][]u8{cap: raw_passages.len}
	for new_id in 0 .. raw_passages.len {
		orig_id := if new_id < relayout.new_to_old.len { relayout.new_to_old[new_id] } else { new_id }
		relayout_passages << raw_passages[orig_id]
	}
	pmap := csr_graph.build_passage_offset_map(relayout_passages)
	hits, stats := csr_graph.beam_search_on_demand(&graph, &pmap, query_vec, contracts.BeamSearchConfig{
		top_k:     top_k
		ef_search: if top_k * 2 > 8 { top_k * 2 } else { 8 }
	}, embed_fn)!
	mut hits_sb := strings.new_builder(hits.len * 48 + 2)
	hits_sb.write_u8(`[`)
	mut top_passage_idx := -1
	for hi, hit in hits {
		if hi > 0 {
			hits_sb.write_u8(`,`)
		}
		orig_pid := if hit.passage_id >= 0 && hit.passage_id < relayout.new_to_old.len {
			relayout.new_to_old[hit.passage_id]
		} else {
			hit.passage_id
		}
		if hi == 0 {
			top_passage_idx = orig_pid
		}
		hits_sb.write_string('{"passage_id":${orig_pid},"distance":${hit.distance:.6f}}')
	}
	hits_sb.write_u8(`]`)
	return srv_http.CsrSearchOutput{
		hits_json:             hits_sb.str()
		top_passage_idx:       top_passage_idx
		recomputed_nodes:      stats.recomputed_nodes
		recomputed_batches:    stats.recomputed_batches
		storage_savings_ratio: savings_ratio
		cut_edges_before:      relayout.cut_edges_before
		cut_edges_after:       relayout.cut_edges_after
		num_blocks:            relayout.num_blocks
	}
}

fn main() {
	run_main_with_args(os.args[1..])
}

fn run_main_with_args(args []string) {
	if es_cli.maybe_run_cli_tool(args) { return }
	if maybe_run_contracts_cli(args) { return }
	if args.len > 0 {
		match args[0] {
			'--verify-kernels' {
				infra.run_kernel_selftest() or {
					eprintln('[engine-synthesis] --verify-kernels error: ${err}')
					exit(1)
				}
				return
			}
			'--weight-selftest' {
				mp := if args.len >= 2 {
					args[1]
				} else {
					'/tmp/es_weight_reader_selftest.safetensors'
				}
				if args.len < 2 {
					weight_reader.run_weight_author(mp) or {
						eprintln('[engine-synthesis] --weight-selftest author error: ${err}')
						exit(1)
					}
				}
				weight_reader.run_weight_selftest(mp) or {
					eprintln('[engine-synthesis] --weight-selftest error: ${err}')
					exit(1)
				}
				return
			}
			'--weight-translate-exl3' {
				if args.len < 3 {
					eprintln('usage: engine-synthesis --weight-translate-exl3 <in_exl3.safetensors> <out_plain.safetensors>')
					exit(2)
				}
				weight_reader.run_weight_translate_exl3(args[1], args[2]) or {
					eprintln('[engine-synthesis] --weight-translate-exl3 error: ${err}')
					exit(1)
				}
				return
			}
			'--weight-export-patch' {
				if args.len < 4 {
					eprintln('usage: engine-synthesis --weight-export-patch <model.safetensors> <target_plain.safetensors> <out.json> [top_k]')
					exit(2)
				}
				tk := if args.len >= 5 {
					parse_cli_int_range('--weight-export-patch top_k', args[4], 1, 1024)
				} else {
					5
				}
				weight_reader.run_weight_export_patch(args[1], args[2], args[3], tk) or {
					eprintln('[engine-synthesis] --weight-export-patch error: ${err}')
					exit(1)
				}
				return
			}
			'--cpu-chat' {
				if args.len < 4 {
					eprintln('usage: engine-synthesis --cpu-chat <model_dir> <plain.safetensors> <prompt> [max_tokens] [patch.json]')
					exit(2)
				}
				mt := if args.len >= 5 {
					parse_cli_int_range('--cpu-chat max_tokens', args[4], 1, 65536)
				} else {
					32
				}
				pp := if args.len >= 6 { args[5] } else { '' }
				cpu.run_cpu_chat_with_cfg(args[1], args[2], args[3], mt, pp, build_cpu_kv_env_config()) or {
					eprintln('[engine-synthesis] --cpu-chat error: ${err}')
					exit(1)
				}
				return
			}
			'--http-bench-gsm8k' {
				if args.len < 5 {
					eprintln('usage: engine-synthesis --http-bench-gsm8k <url> <model_name> <gsm8k_rows.json> <patch.json> [n_items] [max_tokens]')
					exit(2)
				}
				ni := if args.len >= 6 {
					parse_cli_int_range('--http-bench-gsm8k n_items', args[5], 1, 100000)
				} else {
					50
				}
				mt := if args.len >= 7 {
					parse_cli_int_range('--http-bench-gsm8k max_tokens', args[6], 1, 65536)
				} else {
					512
				}
				weight_reader.run_http_bench_gsm8k(args[1], args[2], args[3], args[4], ni, mt) or {
					eprintln('[engine-synthesis] --http-bench-gsm8k error: ${err}')
					exit(1)
				}
				return
			}
			else {}
		}
	}
	// Inject composition-root runtime directory env before RuntimeConfig{} defaults evaluate.
	config.set_runtime_dirs_env(config.RuntimeDirsEnv{
		xdg_runtime_dir: os.getenv('XDG_RUNTIME_DIR')
		xdg_cache_home:  os.getenv('XDG_CACHE_HOME')
		home:            os.getenv('HOME')
	})
	mut cfg := config.RuntimeConfig{}
	mut opts := srv_http.ServerOptions{}
	apply_env_overrides(mut cfg, mut opts)
	mut mode := 'serve'
	mut cli_sets := map[string]string{}
	mut kld_corpus_path := ''
	mut kld_base_out := ''
	mut kld_ref_path := ''
	mut has_draft_mode_override := false
	mut backend_name := ''
	mut backend_require_fp8 := false
	mut backend_min_smem := 0
	mut vulkan_smem_bytes := 0
	mut vulkan_workgroup := 0
	mut seismic_plan_raw := ''
	mut nvrtc_validate := false
	mut nvrtc_sm_arch := 0
	mut nvrtc_fast_math := false
	mut nvrtc_fp8 := false
	mut dual_gpu_raw := ''
	mut rdna_uma_bytes := 0
	mut mhc_iters := 0
	mut depth_attn_enabled := false
	mut depth_attn_explicit := false
	mut depth_attn_temp := 0.0
	mut moe_offload := false
	mut moe_offload_explicit := false
	mut moe_reorder := false
	mut moe_reorder_explicit := false
	mut moe_reorder_hot_prefix := 8
	mut moe_reorder_min_steps := 1
	mut abl_layer := -1
	mut abl_pos_file := ''
	mut abl_neg_file := ''
	mut abl_out := ''
	mut abl_tensor := ''
	mut abl_strength := 1.0
	mut abl_second_alpha := 0.0
	mut abl_max_samples := 8
	mut log_format := 'auto'
	mut log_level := 'info'
	mut bn_hw_spec := ''
	mut bn_dump_hw := ''
	mut bn_reconcile := ''
	mut bn_w5_bench := ''
	mut bn_counterfactual := ''
	mut bn_cuobjdump := ''
	mut bn_microbench := ''
	mut bn_mem_bw_gbs := 0.0
	mut bn_device := 0
	mut bn_json := false
	mut img_enabled := false
	mut img_only := false
	mut img_audio_ready := false
	mut img_models_dir := ''
	mut img_te_dir := ''
	mut img_lora_dir := ''
	mut img_emb_dir := ''
	mut img_cn_dir := ''
	mut img_lora_mb := media.default_lora_cache_mb
	mut img_cn_mb := media.default_controlnet_cache_mb
	mut img_vram_mb := 0
	mut allowed_model_roots := ''
	mut pa_url := ''
	mut pa_model := ''
	mut pa_key := ''
	mut pa_allow_net := ''
	mut pa_allow_private := false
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
			'--bottlenecks' {
				mode = 'bottlenecks'
			}
			'--dump-hw-spec' {
				val, ni := require_flag_val('--dump-hw-spec', has_eq, eq_val, args, i)
				i = ni
				bn_dump_hw = val
				if mode == 'serve' {
					mode = 'bottlenecks'
				}
			}
			'--hw-spec' {
				val, ni := require_flag_val('--hw-spec', has_eq, eq_val, args, i)
				i = ni
				bn_hw_spec = val
			}
			'--reconcile' {
				val, ni := require_flag_val('--reconcile', has_eq, eq_val, args, i)
				i = ni
				bn_reconcile = val
			}
			'--w5-bench' {
				val, ni := require_flag_val('--w5-bench', has_eq, eq_val, args, i)
				i = ni
				bn_w5_bench = val
			}
			'--counterfactual' {
				val, ni := require_flag_val('--counterfactual', has_eq, eq_val, args, i)
				i = ni
				bn_counterfactual = val
			}
			'--cuobjdump-file' {
				val, ni := require_flag_val('--cuobjdump-file', has_eq, eq_val, args, i)
				i = ni
				bn_cuobjdump = val
			}
			'--microbench-json' {
				val, ni := require_flag_val('--microbench-json', has_eq, eq_val, args, i)
				i = ni
				bn_microbench = val
			}
			'--mem-bw-gbs' {
				val, ni := require_flag_val('--mem-bw-gbs', has_eq, eq_val, args, i)
				i = ni
				bn_mem_bw_gbs = parse_cli_f64_range('--mem-bw-gbs', val, 0.0, 100000.0)
			}
			'--device' {
				val, ni := require_flag_val('--device', has_eq, eq_val, args, i)
				i = ni
				bn_device = parse_cli_int_range('--device', val, 0, 255)
			}
			'--json' {
				bn_json = true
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
			'--serve-multimodal' {
				mode = 'serve'
				img_enabled = true
				img_audio_ready = true
			}
			'--serve-image' {
				mode = 'serve'
				img_enabled = true
				img_only = true
			}
			'--image-models-dir' {
				v, ni := require_flag_val('--image-models-dir', has_eq, eq_val, args, i)
				i = ni
				img_models_dir = v
				img_enabled = true
			}
			'--text-encoder-dir' {
				v, ni := require_flag_val('--text-encoder-dir', has_eq, eq_val, args, i)
				i = ni
				img_te_dir = v
			}
			'--lora-dir' {
				v, ni := require_flag_val('--lora-dir', has_eq, eq_val, args, i)
				i = ni
				img_lora_dir = v
			}
			'--embeddings-dir' {
				v, ni := require_flag_val('--embeddings-dir', has_eq, eq_val, args, i)
				i = ni
				img_emb_dir = v
			}
			'--controlnet-dir' {
				v, ni := require_flag_val('--controlnet-dir', has_eq, eq_val, args, i)
				i = ni
				img_cn_dir = v
			}
			'--lora-cache-mb' {
				v, ni := require_flag_val('--lora-cache-mb', has_eq, eq_val, args, i)
				i = ni
				img_lora_mb = parse_cli_int_range('--lora-cache-mb', v, 0, 1048576)
			}
			'--controlnet-cache-mb' {
				v, ni := require_flag_val('--controlnet-cache-mb', has_eq, eq_val, args, i)
				i = ni
				img_cn_mb = parse_cli_int_range('--controlnet-cache-mb', v, 0, 1048576)
			}
			'--vram-budget-mb' {
				v, ni := require_flag_val('--vram-budget-mb', has_eq, eq_val, args, i)
				i = ni
				img_vram_mb = parse_cli_int_range('--vram-budget-mb', v, 0, 1048576)
			}
			'--allowed-model-roots' {
				v, ni := require_flag_val('--allowed-model-roots', has_eq, eq_val, args, i)
				i = ni
				allowed_model_roots = v.trim_space()
			}
			'--prompt-assist-url' {
				v, ni := require_flag_val('--prompt-assist-url', has_eq, eq_val, args, i)
				i = ni
				pa_url = v.trim_space()
			}
			'--prompt-assist-model' {
				v, ni := require_flag_val('--prompt-assist-model', has_eq, eq_val, args, i)
				i = ni
				pa_model = v.trim_space()
			}
			'--prompt-assist-api-key' {
				v, ni := require_flag_val('--prompt-assist-api-key', has_eq, eq_val, args, i)
				i = ni
				pa_key = v.trim_space()
			}
			'--prompt-assist-allow-net' {
				v, ni := require_flag_val('--prompt-assist-allow-net', has_eq, eq_val, args, i)
				i = ni
				pa_allow_net = v.trim_space()
			}
			'--prompt-assist-allow-private' {
				if has_eq {
					pa_allow_private = parse_cli_bool('--prompt-assist-allow-private', eq_val)
				} else {
					pa_allow_private = true
				}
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
			'--host-ram-reserve-mb' {
				val, ni := require_flag_val('--host-ram-reserve-mb', has_eq, eq_val, args, i)
				i = ni
				cfg.host_ram_reserve_mb = parse_cli_int_range('--host-ram-reserve-mb', val, 0, 524288)
			}
			'--host-ram-limit-mb' {
				val, ni := require_flag_val('--host-ram-limit-mb', has_eq, eq_val, args, i)
				i = ni
				cfg.host_ram_limit_mb = parse_cli_int_range('--host-ram-limit-mb', val, 0, 16777216)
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
				} else if dm in ['mtp', 'hybrid', 'dflash', 'ngram', 'off'] {
					cfg.draft_mode = dm
					has_draft_mode_override = true
				} else {
					eprintln('[engine-synthesis] --draft-mode must be mtp, hybrid, dflash, ngram, or off, got: ${val}')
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
				sync_cache_mode(mut cfg, mut opts, codecs.kv_codec_name(codecs.parse_kv_codec(codec)).to_upper())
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
				if env_prefill_fp4_disabled() {
					cfg.prefill_nvfp4_enabled = false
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
			'--log-format' {
				val, ni := require_flag_val('--log-format', has_eq, eq_val, args, i)
				i = ni
				lf := val.trim_space().to_lower()
				if lf !in ['auto', 'text', 'json'] {
					eprintln('[engine-synthesis] --log-format must be auto, text, or json: ${val}')
					exit(2)
				}
				log_format = lf
			}
			'--log-level' {
				val, ni := require_flag_val('--log-level', has_eq, eq_val, args, i)
				i = ni
				ll := val.trim_space().to_lower()
				if ll !in ['error', 'warn', 'info', 'debug'] {
					eprintln('[engine-synthesis] --log-level must be error, warn, info, or debug: ${val}')
					exit(2)
				}
				log_level = ll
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
			'--backend' {
				val, ni := require_flag_val('--backend', has_eq, eq_val, args, i)
				i = ni
				backend_name = val.trim_space()
			}
			'--backend-require-fp8' {
				if has_eq {
					backend_require_fp8 = parse_cli_bool('--backend-require-fp8', eq_val)
				} else {
					backend_require_fp8 = true
				}
			}
			'--backend-min-smem' {
				val, ni := require_flag_val('--backend-min-smem', has_eq, eq_val, args, i)
				i = ni
				backend_min_smem = parse_cli_int_range('--backend-min-smem', val, 0, 1048576)
			}
			'--vulkan-smem-preflight' {
				val, ni := require_flag_val('--vulkan-smem-preflight', has_eq, eq_val, args, i)
				i = ni
				vulkan_smem_bytes = parse_cli_int_range('--vulkan-smem-preflight', val, 1, 1048576)
			}
			'--vulkan-workgroup' {
				val, ni := require_flag_val('--vulkan-workgroup', has_eq, eq_val, args, i)
				i = ni
				vulkan_workgroup = parse_cli_int_range('--vulkan-workgroup', val, 1, 1024)
			}
			'--seismic-plan' {
				val, ni := require_flag_val('--seismic-plan', has_eq, eq_val, args, i)
				i = ni
				seismic_plan_raw = val.trim_space()
			}
			'--nvrtc-check' {
				val, ni := require_flag_val('--nvrtc-check', has_eq, eq_val, args, i)
				i = ni
				nvrtc_validate = true
				nvrtc_sm_arch = parse_cli_int_range('--nvrtc-check', val, 1, 999)
			}
			'--nvrtc-fast-math' {
				if has_eq {
					nvrtc_fast_math = parse_cli_bool('--nvrtc-fast-math', eq_val)
				} else {
					nvrtc_fast_math = true
				}
			}
			'--nvrtc-fp8' {
				if has_eq {
					nvrtc_fp8 = parse_cli_bool('--nvrtc-fp8', eq_val)
				} else {
					nvrtc_fp8 = true
				}
			}
			'--dual-gpu-peer' {
				val, ni := require_flag_val('--dual-gpu-peer', has_eq, eq_val, args, i)
				i = ni
				dual_gpu_raw = val.trim_space()
			}
			'--rdna-uma-guard' {
				val, ni := require_flag_val('--rdna-uma-guard', has_eq, eq_val, args, i)
				i = ni
				rdna_uma_bytes = parse_cli_int_range('--rdna-uma-guard', val, 1, 2147483647)
			}
			'--mhc-sinkhorn-iters' {
				val, ni := require_flag_val('--mhc-sinkhorn-iters', has_eq, eq_val, args, i)
				i = ni
				mhc_iters = parse_cli_int_range('--mhc-sinkhorn-iters', val, 1, 256)
			}
			'--depth-attn' {
				depth_attn_explicit = true
				if has_eq {
					depth_attn_enabled = parse_cli_bool('--depth-attn', eq_val)
				} else if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					depth_attn_enabled = parse_cli_bool('--depth-attn', args[i])
				} else {
					depth_attn_enabled = true
				}
			}
			'--depth-attn-temp' {
				val, ni := require_flag_val('--depth-attn-temp', has_eq, eq_val, args, i)
				i = ni
				depth_attn_temp = parse_cli_f64_range('--depth-attn-temp', val, 0.000001, 1000.0)
			}
			'--moe-offload' {
				moe_offload_explicit = true
				if has_eq {
					moe_offload = parse_cli_bool('--moe-offload', eq_val)
				} else if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					moe_offload = parse_cli_bool('--moe-offload', args[i])
				} else {
					moe_offload = true
				}
			}
			'--moe-reorder' {
				moe_reorder_explicit = true
				if has_eq {
					moe_reorder = parse_cli_bool('--moe-reorder', eq_val)
				} else if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					moe_reorder = parse_cli_bool('--moe-reorder', args[i])
				} else {
					moe_reorder = true
				}
			}
			'--moe-reorder-hot-prefix' {
				val, ni := require_flag_val('--moe-reorder-hot-prefix', has_eq, eq_val, args, i)
				i = ni
				moe_reorder_hot_prefix = parse_cli_int_range('--moe-reorder-hot-prefix', val, 0, 1024)
			}
			'--moe-reorder-min-steps' {
				val, ni := require_flag_val('--moe-reorder-min-steps', has_eq, eq_val, args, i)
				i = ni
				moe_reorder_min_steps = parse_cli_int_range('--moe-reorder-min-steps', val, 1, 1000)
			}
			'--abliterate-bake' {
				mode = 'abliterate'
			}
			'--abl-layer' {
				val, ni := require_flag_val('--abl-layer', has_eq, eq_val, args, i)
				i = ni
				abl_layer = parse_cli_int_range('--abl-layer', val, 0, 1024)
			}
			'--abl-pos-file' {
				val, ni := require_flag_val('--abl-pos-file', has_eq, eq_val, args, i)
				i = ni
				abl_pos_file = val.trim_space()
			}
			'--abl-neg-file' {
				val, ni := require_flag_val('--abl-neg-file', has_eq, eq_val, args, i)
				i = ni
				abl_neg_file = val.trim_space()
			}
			'--abl-out' {
				val, ni := require_flag_val('--abl-out', has_eq, eq_val, args, i)
				i = ni
				abl_out = val.trim_space()
			}
			'--abl-tensor' {
				val, ni := require_flag_val('--abl-tensor', has_eq, eq_val, args, i)
				i = ni
				abl_tensor = val.trim_space()
			}
			'--abl-strength' {
				val, ni := require_flag_val('--abl-strength', has_eq, eq_val, args, i)
				i = ni
				abl_strength = f32(parse_cli_f64_range('--abl-strength', val, 0.0, 1.0))
			}
			'--abl-second-alpha' {
				val, ni := require_flag_val('--abl-second-alpha', has_eq, eq_val, args, i)
				i = ni
				abl_second_alpha = f32(parse_cli_f64_range('--abl-second-alpha', val, 0.0, 2.0))
			}
			'--abl-max-samples' {
				val, ni := require_flag_val('--abl-max-samples', has_eq, eq_val, args, i)
				i = ni
				abl_max_samples = parse_cli_int_range('--abl-max-samples', val, 1, 4096)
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

	if mhc_iters > 0 {
		os.setenv('ESV_MHC_SINKHORN_ITERS', '${mhc_iters}', true)
	}
	if depth_attn_explicit {
		os.setenv('ESV_DEPTH_ATTNRES', if depth_attn_enabled { 'true' } else { 'false' }, true)
	}
	if depth_attn_temp > 0.0 {
		os.setenv('ESV_DEPTH_ATTNRES_TEMP', '${depth_attn_temp}', true)
	}
	if moe_offload_explicit {
		os.setenv('ESV_MOE_OFFLOAD', if moe_offload { 'true' } else { 'false' }, true)
	}
	if moe_reorder_explicit {
		os.setenv('ESV_MOE_REORDER', if moe_reorder { 'true' } else { 'false' }, true)
	}
	if moe_reorder_hot_prefix != 8 {
		os.setenv('ESV_MOE_REORDER_HOT_PREFIX', '${moe_reorder_hot_prefix}', true)
	}
	if moe_reorder_min_steps != 1 {
		os.setenv('ESV_MOE_REORDER_MIN_STEPS', '${moe_reorder_min_steps}', true)
	}
	backend_requested := backend_name.len > 0 || backend_require_fp8 || backend_min_smem > 0
		|| vulkan_smem_bytes > 0 || seismic_plan_raw.len > 0 || nvrtc_validate || dual_gpu_raw.len > 0
		|| rdna_uma_bytes > 0
	if backend_requested {
		mut seismic_plan := infra.SeismicKernelPlan{}
		if seismic_plan_raw.len > 0 {
			parts := seismic_plan_raw.split(':')
			if parts.len < 5 || parts.len > 7 {
				eprintln('[engine-synthesis] --seismic-plan expects OP:TILE_M:TILE_N:TILE_K:SMEM[:fp8][:nvfp4]')
				exit(2)
			}
			sop := match parts[0].trim_space().to_lower() {
				'gemv_quant' { infra.SeismicOpKind.gemv_quant }
				'rmsnorm_fused' { infra.SeismicOpKind.rmsnorm_fused }
				'flash_attn' { infra.SeismicOpKind.flash_attn }
				'moe_route' { infra.SeismicOpKind.moe_route }
				'gdn_recur' { infra.SeismicOpKind.gdn_recur }
				else {
					eprintln('[engine-synthesis] unknown --seismic-plan op: ${parts[0]}')
					exit(2)
				}
			}
			seismic_plan = infra.SeismicKernelPlan{
				op:             sop
				tile_m:         u32(parse_cli_int_range('--seismic-plan tile_m', parts[1], 1, 65536))
				tile_n:         u32(parse_cli_int_range('--seismic-plan tile_n', parts[2], 1, 65536))
				tile_k:         u32(parse_cli_int_range('--seismic-plan tile_k', parts[3], 1, 65536))
				smem_bytes:     u32(parse_cli_int_range('--seismic-plan smem', parts[4], 1, 1048576))
				requires_fp8:   parts.len > 5 && parse_cli_bool('--seismic-plan fp8', parts[5])
				requires_nvfp4: parts.len > 6 && parse_cli_bool('--seismic-plan nvfp4', parts[6])
			}
		}
		mut peer_a := 0
		mut peer_b := 1
		mut peer_payload := u64(0)
		if dual_gpu_raw.len > 0 {
			parts := dual_gpu_raw.split(':')
			if parts.len != 3 {
				eprintln('[engine-synthesis] --dual-gpu-peer expects A:B:PAYLOAD_BYTES')
				exit(2)
			}
			peer_a = parse_cli_int_range('--dual-gpu-peer A', parts[0], 0, 255)
			peer_b = parse_cli_int_range('--dual-gpu-peer B', parts[1], 0, 255)
			payload := strconv.parse_int(parts[2].trim_space(), 10, 64) or {
				eprintln('[engine-synthesis] invalid --dual-gpu-peer payload: ${parts[2]}')
				exit(2)
			}
			if payload <= 0 {
				eprintln('[engine-synthesis] --dual-gpu-peer payload must be > 0')
				exit(2)
			}
			peer_payload = u64(payload)
		}
		validate_backend_cli(&infra.BackendStartupRequest{
			requested_backend:     backend_name
			require_fp8:           backend_require_fp8
			min_smem_bytes:        u32(backend_min_smem)
			vulkan_preflight:      vulkan_smem_bytes > 0
			vulkan_smem_bytes:     u32(vulkan_smem_bytes)
			vulkan_workgroup_size: u32(if vulkan_workgroup > 0 { vulkan_workgroup } else { 256 })
			seismic_validate:      seismic_plan_raw.len > 0
			seismic_plan:          seismic_plan
			nvrtc_validate:        nvrtc_validate
			nvrtc_fast_math:       nvrtc_fast_math
			nvrtc_fp8:             nvrtc_fp8
			nvrtc_sm_arch:         nvrtc_sm_arch
			dual_gpu_validate:     dual_gpu_raw.len > 0
			dual_gpu_a:            peer_a
			dual_gpu_b:            peer_b
			dual_gpu_payload:      peer_payload
			rdna_guard_validate:   rdna_uma_bytes > 0
			rdna_requested_bytes:  u64(rdna_uma_bytes)
		})
	}
	if !has_draft_mode_override && cfg.draft_mode != 'hybrid'  && (cfg.dflash_model_dir.len > 0 || cfg.draft_model_dir.len > 0) {
		cfg.draft_mode = 'dflash'
	}

	mut store := config.new_config_store(cfg)
	// Inject env-level EXL3_PREFILL_FP4=0 and runtime hooks before --set so explicit
	// CLI --set prefill_nvfp4_enabled=true wins and all modes honor the env setting.
	store.set_prefill_fp4_disabled(env_prefill_fp4_disabled())
	store.set_cidr_validator(validate_cidr_list_port)
	store.set_apply_hook(sync_cuda_atomics_from_config)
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
	config.validate_config(store.snapshot()) or {
		eprintln('[engine-synthesis] invalid config: ${err}')
		exit(2)
	}
	if opts.dry_run && mode == 'serve' {
		dry_snap := store.snapshot()
		print_dry_run(&dry_snap, &opts, mode)
		return
	}

	match mode {
		'plan' {
			plan_snap := store.snapshot()
			run_plan_mode(&plan_snap)
		}
		'bottlenecks' {
			snap := store.snapshot()
			planner.run_bottleneck_cli(planner.BottleneckCliOptions{
				model_dir:       snap.model_dir
				hw_spec_path:    bn_hw_spec
				dump_hw_path:    bn_dump_hw
				reconcile_path:  bn_reconcile
				w5_bench_path:   bn_w5_bench
				counterfactual:  bn_counterfactual
				cuobjdump_file:  bn_cuobjdump
				microbench_json: bn_microbench
				mem_bw_gbs:      bn_mem_bw_gbs
				device_index:    bn_device
				as_json:         bn_json
			}) or {
				eprintln('[engine-synthesis] --bottlenecks error: ${err}')
				exit(1)
			}
		}
		'doctor' {
			doc_snap := store.snapshot()
			run_doctor_mode(&doc_snap)
		}
		'calibrate' {
			cal_snap := store.snapshot()
			run_calibrate_mode(&cal_snap)
		}
		'tui' {
			tui_snap := store.snapshot()
			run_tui_mode(&tui_snap)
		}
		'trace_layers' {
			if cfg.model_dir.len == 0 {
				eprintln('[engine-synthesis] --trace-layers requires --model-dir <path>')
				exit(2)
			}
			m := runtime.load_model_manifest(cfg.model_dir) or {
				eprintln('[engine-synthesis] manifest error: ${err}')
				exit(1)
			}
			vram_gib := probe_vram_gib(cfg.model_dir, !opts.dry_run)
			q := build_qwen4_exp_from_env(store.snapshot(), m, vram_gib) or {
				eprintln('[engine-synthesis] model build error: ${err}')
				exit(1)
			}
			q.trace_layers()
		}
		'weight_keeper' {
			run_weight_keeper_mode(&cfg)
		}
		'inspect' {
			run_inspect_mode(&cfg) or {
				eprintln('[engine-synthesis] inspect error: ${err}')
				exit(1)
			}
		}
		'verify_mtp' {
			mtp_snap := store.snapshot()
			run_verify_mtp_mode(&mtp_snap)
		}
		'abliterate' {
			abl_snap := store.snapshot()
			run_abliterate_mode(&abl_snap, abl_layer, abl_pos_file, abl_neg_file, abl_out, abl_tensor, f32(abl_strength), f32(abl_second_alpha), abl_max_samples) or {
				eprintln('[engine-synthesis] --abliterate-bake error: ${err}')
				exit(1)
			}
		}
		'conformance' {
			eprintln('[engine-synthesis] --conformance moved to standalone es-conformance (run make conformance)')
			exit(2)
		}
		'kld' {
			kld_snap := store.snapshot()
			run_kld_mode(&kld_snap, opts.dry_run, kld_corpus_path, kld_base_out,
				kld_ref_path)
		}
		else {
			allow_core := os.getenv('ESV_ALLOW_CORE_DUMPS').trim_space() == '1'
			non_dumpable := os.getenv('ESV_NON_DUMPABLE').trim_space() == '1'
			sys.harden_process_memory(allow_core, non_dumpable) or {
				eprintln('[engine-synthesis] ERROR: process memory hardening failed: ${err}')
				exit(1)
			}
			populate_server_env_opts(&cfg, mut opts, log_format, log_level)
			run_serve_mode(mut store, mut opts, build_serve_bootstrap_opts(log_format, log_level,
				img_enabled, img_only, img_audio_ready, img_models_dir, img_te_dir, img_lora_dir,
				img_emb_dir, img_cn_dir, img_lora_mb, img_cn_mb, img_vram_mb, allowed_model_roots,
				pa_url, pa_model, pa_key, pa_allow_net, pa_allow_private))
		}
	}
}
