// Extended heap-safe callback bindings connecting server edge/domain subpackages
// (image_routes, image_agent, security, infra, openai, anthropic, admin) to live
// scheduler, page table, diffusion, and model runtimes with zero stubs.
module http

import config
import contracts
import crypto.sha256
import diffusion.core
import diffusion.engine
import io
import json2
import net
import net.http as nhttp
import scheduler
import server.admin
import server.image_agent
import server.image_routes
import server.infra
import server.prompt_assist
import server.protocols.anthropic
import server.protocols.openai
import server.security
import server.web_tools
import server.wire
import strings
import time
import tokenizer

fn bind_extended_component_callbacks(mut sec_st security.AuthSecurityState, mut infra_st infra.ServerInfraState, mut admin_st admin.AdminHandler, mut img_st image_routes.ImageRoutesHandler, mut agent_st image_agent.ImageAgentRouteState, mut pa_st prompt_assist.PromptAssistState, mut wt_st web_tools.WebToolsState, mut oai_st openai.OpenAiProtocolState, mut anth_st anthropic.AnthropicCtx, mut cfg_store config.ConfigStore, mut pt scheduler.PageTable, mut sched scheduler.Scheduler, mut guest_guard scheduler.GuestModeGuard, ns_hash u64, opts ServerOptions, tok_opt ?tokenizer.BpeTokenizer) {
	mut cs_ref := &cfg_store
	mut pt_ref := &pt
	mut sched_ref := &sched
	mut gg_ref := &guest_guard
	mut sec_ref := &sec_st
	mut admin_ref := &admin_st
	mut img_ref := &img_st
	mut agent_ref := &agent_st
	mut pa_ref := &pa_st
	mut wt_ref := &wt_st
	mut oai_ref := &oai_st
	mut infra_ref := &infra_st
	mut anth_ref := &anth_st
	mut mdl_ref := opts.model
	cog_hooks := scheduler.build_cognition_protocol_hooks()
	cache_mode := opts.cache_mode

	// ImageRoutes (5/5).
	img_st.handle_image_assets_fn = fn [mut admin_ref] (req nhttp.Request, query map[string]string) nhttp.Response {
		return admin_ref.handle_image_assets(req, query)
	}
	img_st.handle_image_asset_upload_fn = fn [mut admin_ref] (req nhttp.Request, query map[string]string) nhttp.Response {
		return admin_ref.handle_image_asset_upload(req, query)
	}
	img_st.handle_image_agent_skills_list_fn = fn [mut agent_ref] (req nhttp.Request) nhttp.Response {
		return agent_ref.handle_image_agent_skills_list(req)
	}
	img_st.handle_image_agent_skills_save_fn = fn [mut agent_ref] (req nhttp.Request) nhttp.Response {
		return agent_ref.handle_image_agent_skills_save(req)
	}
	img_st.handle_image_agent_skills_del_fn = fn [mut agent_ref] (req nhttp.Request, id string) nhttp.Response {
		return agent_ref.handle_image_agent_skills_delete(req, id)
	}

	// PromptAssist (2/2).
	pa_st.read_catalog_snap_fn = fn [mut img_ref] () prompt_assist.PromptAssistCatalogSnapshot {
		s := image_routes.read_image_catalog_snapshot(mut img_ref)
		mut cns := []prompt_assist.PromptAssistCatalogControlNet{cap: s.controlnets.len}
		for cn in s.controlnets {
			cns << prompt_assist.PromptAssistCatalogControlNet{
				name: cn.name
				arch: cn.arch
			}
		}
		return prompt_assist.PromptAssistCatalogSnapshot{
			enabled:      s.enabled
			active_model: s.active_model
			active_arch:  s.active_arch
			model_arches: s.model_arches.clone()
			controlnets:  cns
			lora_names:   s.lora_names.clone()
			ready_neural: s.ready_neural.clone()
		}
	}
	pa_st.infer_arch_fn = image_routes.infer_image_arch_from_name

	// ImageAgent (22/22).
	agent_st.read_prompt_assist_cfg_fn = fn [mut pa_ref] () (string, string, string, string) {
		return prompt_assist.read_prompt_assist_config(mut pa_ref)
	}
	agent_st.web_tools_flags_fn = fn [cs_ref] () (bool, bool) {
		cfg := cs_ref.snapshot()
		return cfg.server_tools_enabled, cfg.searxng_url.trim_space().len > 0
	}
	agent_st.web_tools_ctx_fn = fn [mut wt_ref] () &web_tools.ServerToolContext {
		return wt_ref.get_tool_ctx()
	}
	agent_st.split_tool_media_fn = cog_hooks.split_tool_media_to_synthetic_user
	agent_st.read_catalog_snap_fn = fn [mut img_ref] () image_agent.AgentCatalogSnapshot {
		s := image_routes.read_image_catalog_snapshot(mut img_ref)
		return image_agent.AgentCatalogSnapshot{
			enabled:            s.enabled
			active_model:       s.active_model
			active_arch:        s.active_arch
			model_arches:       s.model_arches.clone()
			models_json:        s.models_json
			controlnets_json:   s.controlnets_json
			loras_json:         s.loras_json
			preprocessors_json: s.preprocessors_json
		}
	}
	agent_st.get_gen_timeout_ms_fn = fn [mut img_ref] () i64 {
		return image_routes.get_image_gen_timeout_ms(mut img_ref)
	}
	agent_st.begin_gen_watchdog_fn = fn [mut img_ref] (timeout_ms i64) {
		image_routes.begin_image_gen_watchdog(mut img_ref, timeout_ms)
	}
	agent_st.end_gen_watchdog_fn = fn [mut img_ref] (failed bool, err_msg string) (bool, bool) {
		return image_routes.end_image_gen_watchdog(mut img_ref, failed, err_msg)
	}
	agent_st.get_interrupt_epoch_fn = fn [mut img_ref] () i64 {
		return image_routes.get_image_interrupt_epoch(mut img_ref)
	}
	agent_st.lookup_model_arch_fn = fn [mut img_ref] (name string) string {
		return image_routes.lookup_image_model_arch_with_state(mut img_ref, name)
	}
	agent_st.decode_selection_mask_fn = image_routes.decode_selection_mask_b64
	agent_st.encode_selection_mask_fn = image_routes.encode_selection_mask_b64
	agent_st.preprocess_image_fn = fn [mut img_ref] (img_b64 string, kind core.PreprocessorKind, params core.PreprocParams, entry_epoch i64) !([]u8, string, string) {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return []u8{}, 'image_engine_unavailable', 'image_engine_unavailable'
		}
		if image_routes.get_image_interrupt_epoch(mut img_ref) != entry_epoch {
			return []u8{}, 'cancelled', 'cancelled before preprocess'
		}
		mut st := img_ref.image_state
		st.mu.@lock()
		defer {
			st.mu.unlock()
		}
		enc := st.engine.preprocess_image(img_b64, kind, params) or {
			image_routes.update_image_health_snapshot_locked(st)
			return err
		}
		image_routes.update_image_health_snapshot_locked(st)
		return enc.data, '', ''
	}
	agent_st.image_engine_ready_fn = fn [img_ref] () bool {
		return img_ref.image_state != unsafe { nil } && img_ref.image_state.engine != unsafe { nil }
	}
	agent_st.resolve_diff_model_fn = fn [mut img_ref] (req_m string, sess_m string) (string, string, string, string, string) {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return '', '', '', '[]', 'image_engine_unavailable'
		}
		mut st := img_ref.image_state
		st.mu.@lock()
		defer {
			st.mu.unlock()
		}
		prev := st.engine.health_summary().active_model.trim_space()
		name, arch := image_agent.resolve_agent_diffusion_model(req_m, sess_m, st.engine) or {
			avail := '[${st.engine.list_models().map(infra.jstr(it.name)).join(',')}]'
			return '', '', prev, avail, err.msg()
		}
		return name, arch, prev, '', ''
	}
	agent_st.diffusion_list_loras_fn = fn [img_ref] () []engine.LoraInfo {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return []engine.LoraInfo{}
		}
		return img_ref.image_state.engine.list_loras()
	}
	agent_st.diffusion_list_cns_fn = fn [img_ref] () []engine.ControlNetInfo {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return []engine.ControlNetInfo{}
		}
		return img_ref.image_state.engine.list_controlnets()
	}
	agent_st.diffusion_generate_fn = fn [mut img_ref] (req &core.ImageGenRequest) !engine.ImageGenResult {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return error('image_engine_unavailable')
		}
		return img_ref.image_state.engine.generate(req)!
	}
	agent_st.diffusion_edit_fn = fn [mut img_ref] (req core.ImageEditRequest) !engine.ImageGenResult {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return error('image_engine_unavailable')
		}
		return img_ref.image_state.engine.edit(req)!
	}
	agent_st.diffusion_active_model_fn = fn [img_ref] () string {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return ''
		}
		return img_ref.image_state.engine.health_summary().active_model
	}
	agent_st.update_catalog_snap_fn = fn [mut img_ref] () {
		if img_ref.image_state != unsafe { nil } {
			image_routes.update_image_catalog_snapshot_locked(img_ref.image_state)
		}
	}
	agent_st.update_health_snap_fn = fn [mut img_ref] () {
		if img_ref.image_state != unsafe { nil } {
			image_routes.update_image_health_snapshot_locked(img_ref.image_state)
		}
	}

	// Security (9/9; caller_can_access_response_fn uses live active_api_key/scoped_auth in bind_handler_callbacks).
	is_embed_only := opts.embed_only
		|| (opts.model != unsafe { nil } && opts.model.active_arch.family == .embedding_gemma2)
	has_backend := opts.model != unsafe { nil } || opts.forward_fn != none || opts.infer_fn != none
		|| opts.dry_run || is_embed_only
	sec_st.readiness_fn = fn [mut img_ref, pt_ref, sched_ref, has_backend, is_embed_only] () (bool, bool) {
		if img_ref != unsafe { nil } && image_routes.image_engine_is_active(mut img_ref) {
			return true, true
		}
		prefill_ready := pt_ref != unsafe { nil } && sched_ref != unsafe { nil }
		decode_ready := prefill_ready && has_backend && (pt_ref.pages.len > 0 || is_embed_only)
		return prefill_ready, decode_ready
	}
	sec_st.request_owner_principal_fn = fn [mut sec_ref] (req nhttp.Request) string {
		k := wire.extract_presented_api_key(req)
		if k.len > 0 {
			return sha256.sum256(k.bytes()).hex()
		}
		cookie := wire.extract_session_cookie(req)
		if cookie.len > 0 && sec_ref.cookie_signer.verify_session(cookie, time.now().unix()) {
			return sha256.sum256('session:${cookie}'.bytes()).hex()
		}
		return ''
	}
	sec_st.sgf_offload_turns_fn = fn [mut wt_ref] (conv_id string, dropped []contracts.CompactionTurn, base_pos int) {
		mut ctx := wt_ref.get_tool_ctx()
		if ctx != unsafe { nil } && ctx.sgf_ctrl != unsafe { nil } {
			mut sgf_c := ctx.sgf_ctrl
			_ = scheduler.offload_compacted_turns_to_sgf(mut sgf_c, conv_id, dropped, base_pos)
		}
	}
	sec_st.radix_peek_fn = fn [mut pt_ref, mut sched_ref] (toks []u32, ps int, eff_ns u64, has_salt bool) (int, int, int, int, string) {
		return admin.admin_radix_peek(mut pt_ref, mut sched_ref, toks, ps, eff_ns, has_salt)
	}
	sec_st.radix_release_fn = fn [mut pt_ref, mut sched_ref] (snap_id int, seq_id int, sys_key string, evict_pages int) (int, bool) {
		return admin.admin_radix_release(mut pt_ref, mut sched_ref, snap_id, seq_id, sys_key, evict_pages)
	}
	sec_st.radix_clear_fn = fn [mut pt_ref, mut sched_ref] (include_pinned bool) (int, int, int) {
		return admin.admin_radix_clear(mut pt_ref, mut sched_ref, include_pinned)
	}
	sec_st.hibernate_spill_fn = fn [mut gg_ref, mut pt_ref] () (int, u64, int, string) {
		return admin.admin_hibernate_spill(mut gg_ref, mut pt_ref)
	}
	sec_st.replica_identity_proof_fn = fn [mut sec_ref, cs_ref, mdl_ref, tok_opt, ns_hash, cache_mode] () security.ReplicaIdentityProof {
		cfg := cs_ref.snapshot()
		arch := if mdl_ref != unsafe { nil } && mdl_ref.manifest.cfg.arch.len > 0 {
			mdl_ref.manifest.cfg.arch
		} else {
			'qwen4_exp'
		}
		mc_layers, mc_kvh, mc_hd, mc_vocab := if mdl_ref != unsafe { nil } {
			mc := mdl_ref.manifest.cfg
			mc.num_hidden_layers, mc.num_key_value_heads, mc.head_dim, mc.vocab_size
		} else {
			0, 0, 0, 0
		}
		mut proof := security.compute_replica_identity_proof_with_cache(mut sec_ref.replica_cache, cfg, ns_hash, cache_mode, arch, mc_layers, mc_kvh, mc_hd, mc_vocab)
		if tk := tok_opt {
			mut psb := strings.new_builder(128)
			mut ptoks := 0
			for p in ['Hello, world!', '{"tool":"read_file","args":{"path":"/tmp/a.txt"}}',
				'def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)',
				'The quick brown fox jumps over 12345 lazy dogs.'] {
				ids := tk.encode_readonly(p)
				ptoks += ids.len
				for id in ids {
					psb.write_string('${id},')
				}
				psb.write_u8(`|`)
			}
			tok_sha := sha256.hexhash(psb.str())
			proof = security.ReplicaIdentityProof{
				...proof
				tokenizer_probe_sha256: tok_sha
				equivalence_sha256:     sha256.hexhash('${proof.code_sha256}|${proof.weights_sha256}|${tok_sha}|${proof.namespace_hash}')
				probe_token_count:      ptoks
			}
		}
		return proof
	}

	// Infra (12/12; owner_snapshot_fn bound in bind_handler_callbacks).
	infra_st.rate_limiter = sec_ref.rate_limiter
	infra_st.rate_limit_rps = sec_ref.rate_limit_rps
	infra_st.effective_compaction_secret_fn = fn [mut sec_ref, oai_ref] () []u8 {
		return openai.effective_compaction_secret(mut sec_ref.persistent_compaction_key,
			sec_ref.compaction_secret, oai_ref.force_ephemeral_compaction_secret,
			oai_ref.compaction_home_dir)
	}
	mut sig_st_ref := sec_ref.anthropic_sig_state
	sig_cfg := anthropic.AnthropicSigConfig{
		thinking_sig_key: opts.auth_cfg.thinking_sig_key
	}
	infra_st.parse_anthropic_messages_fn = fn [mut sig_st_ref, sig_cfg] (req_map map[string]json2.Any) !([]tokenizer.ChatMessage, []infra.MediaAttachment, []int) {
		msgs, ordered_media, ckpt_msg_idxs, _ := anthropic.parse_anthropic_messages_full_with_ttls_in(mut sig_st_ref, sig_cfg, req_map)!
		return msgs, ordered_media, ckpt_msg_idxs
	}
	infra_st.parse_anthropic_tools_fn = anthropic.parse_anthropic_tools
	parse_budget_cb := fn [infra_ref] (req_map map[string]json2.Any, logit_bias map[int]f32, want_logprobs bool, top_logprobs int) !infra.RequestForwardExtras {
		return parse_request_budget_extras_with_draft_confidence(req_map, logit_bias, want_logprobs,
			top_logprobs, infra_ref.transport_cfg.draft_confidence)
	}
	infra_st.parse_request_budget_extras_fn = parse_budget_cb
	oai_st.parse_request_budget_extras_fn = parse_budget_cb
	anth_st.parse_request_budget_extras_fn = parse_budget_cb
	infra_st.serve_prefill_ws_fn = fn [mut oai_ref] (req nhttp.Request, reader_ptr voidptr, mut conn net.TcpConn) {
		mut reader := unsafe { &io.BufferedReader(reader_ptr) }
		openai.serve_prefill_websocket(mut oai_ref, req, mut reader, mut conn)
	}
	infra_st.serve_responses_ws_fn = fn [mut oai_ref] (req nhttp.Request, reader_ptr voidptr, mut conn net.TcpConn) {
		mut reader := unsafe { &io.BufferedReader(reader_ptr) }
		openai.serve_responses_websocket(mut oai_ref, req, mut reader, mut conn)
	}
	infra_st.prepare_responses_prompt_fn = fn [mut oai_ref] (req nhttp.Request, m map[string]json2.Any, allow_empty bool) !infra.InfraPreparedResponsesRequest {
		p := openai.prepare_responses_prompt_for_req(mut oai_ref, req, m, none, allow_empty)!
		return infra.InfraPreparedResponsesRequest{
			prompt:        p.prompt
			msgs:          p.msgs
			media:         p.media
			params:        p.params
			enable_think:  p.enable_think
			fwd_extras:    p.fwd_extras
			metadata_json: p.metadata_json
		}
	}
	infra_st.store_snapshot_fn = fn [mut sched_ref] (bump_epoch bool) infra.InfraStoreSnapshot {
		if sched_ref == unsafe { nil } || sched_ref.store == unsafe { nil } {
			return infra.InfraStoreSnapshot{}
		}
		mut st := sched_ref.store
		gh, gm, gt := st.gs_stats()
		ep := if bump_epoch { st.bump_epoch() } else { st.epoch }
		return infra.InfraStoreSnapshot{
			attached:    true
			gs_hit_rate: st.gs_hit_rate()
			gs_hits:     gh
			gs_misses:   gm
			gs_tokens:   gt
			epoch:       ep
		}
	}
	infra_st.disk_snapshot_fn = fn [pt_ref] () infra.InfraDiskSnapshot {
		if pt_ref == unsafe { nil } || pt_ref.disk_tier == unsafe { nil } {
			return infra.InfraDiskSnapshot{}
		}
		ds := pt_ref.disk_tier.stats()
		return infra.InfraDiskSnapshot{
			attached:             true
			total_pages:          ds.total_pages
			used_bytes:           ds.used_bytes
			max_bytes:            ds.max_bytes
			segment_count:        ds.segment_count
			hits:                 ds.hits
			misses:               ds.misses
			writes:               ds.writes
			evictions:            ds.evictions
			flushes:              ds.flushes
			admit_after:          ds.admit_after
			admission_admitted:   ds.admission_admitted
			admission_rejected:   ds.admission_rejected
			branch_anchor_admits: ds.branch_anchor_admits
			io_uring_reads:       ds.io_uring_reads
			io_uring_fallbacks:   ds.io_uring_fallbacks
		}
	}
	infra_st.multimodal_snapshot_fn = fn [mdl_ref] () infra.InfraMultimodalSnapshot {
		if mdl_ref == unsafe { nil } || mdl_ref.vision_enc == unsafe { nil } {
			return infra.InfraMultimodalSnapshot{ model_attached: mdl_ref != unsafe { nil } }
		}
		mut ve := mdl_ref.vision_enc
		ve.cache.mu.@lock()
		ci, ce, cv := ve.cache.cached_hashes.len, ve.cache.cached_embeds.len, ve.cache.cached_videos.len
		mu_b, mc_mb, mm_en := ve.cache.used_bytes, ve.cache.cfg.sysmem_cache_mb, ve.cache.cfg.enabled
		ve.cache.mu.unlock()
		ve.encoder_cache.mu.@lock()
		ve_n, ve_me, ve_ub, ve_mb := ve.encoder_cache.entries.len, ve.encoder_cache.max_entries, ve.encoder_cache.used_bytes, ve.encoder_cache.max_bytes
		ve_h, ve_m, ve_e := ve.encoder_cache.hits, ve.encoder_cache.misses, ve.encoder_cache.evictions
		ve.encoder_cache.mu.unlock()
		vc := ve.vcfg
		return infra.InfraMultimodalSnapshot{
			model_attached:  true
			vision_attached: true
			mm_enabled:      mm_en
			mm_cache_mb:     mc_mb
			mm_used_bytes:   mu_b
			cached_images:   ci
			cached_embeds:   ce
			cached_videos:   cv
			ve_entries:      ve_n
			ve_max_entries:  ve_me
			ve_used_bytes:   ve_ub
			ve_max_bytes:    ve_mb
			ve_hits:         ve_h
			ve_misses:       ve_m
			ve_evictions:    ve_e
			is_pixtral:      vc.is_pixtral
			patch_size:      vc.patch_size
			max_pixels:      vc.max_pixels
			max_tokens:      vc.max_tokens
		}
	}

	// OpenAI (3/3) & Anthropic (3/3).
	oai_st.apply_auto_truncation_if_needed_fn = fn [mut anth_ref] (req_map map[string]json2.Any, max_seq_len int, mut msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, en_think bool, pres_think bool, custom_tpl string, prompt string) !string {
		return anthropic.apply_auto_truncation_if_needed(mut anth_ref, req_map, max_seq_len, mut msgs, tools, en_think, pres_think, custom_tpl, prompt)!
	}
	oai_st.should_keep_decoded_stream_fn = should_keep_decoded_stream
	oai_st.system_one_template_fast_forward_fn = fn (tools_json string, rf_json string, en_think bool) string {
		if mut tc := admin.build_template_controller(tools_json, rf_json, en_think) {
			return tc.next_fast_forward_chunk()
		}
		return ''
	}
	anth_st.has_vision_start_token_fn = fn [tok_opt] () bool {
		if tk := tok_opt {
			return '<|vision_start|>' in tk.added_tokens || '<|vision_start|>' in tk.vocab
		}
		return false
	}
	anth_st.estimate_media_tokens_fn = fn [infra_ref] (media []infra.MediaAttachment) int {
		return infra_ref.estimate_media_tokens(media) or {
			eprintln('[http_wiring] warn=estimate_media_tokens_failed err=${err}')
			0
		}
	}
	anth_st.compute_anthropic_checkpoints_expanded_fn = fn [mut anth_ref] (msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, en_think bool, eff string, ckpts []int, media []infra.MediaAttachment, spans []contracts.ImageEmbedSpan) []int {
		return anthropic.compute_anthropic_checkpoints_expanded(mut anth_ref, msgs, tools, en_think, eff, ckpts, media, spans)
	}

	// Admin KV/snapshot/slot/sleep/wake/cache_memory (13/13; pointer out-params match HEAD).
	admin_st.set_model_cfg_fn = fn [mut mdl_ref] (next_cfg config.RuntimeConfig) {
		if mdl_ref != unsafe { nil } {
			mdl_ref.cfg = next_cfg
		}
	}
	admin_st.snapshot_create_fn = fn [mut admin_ref, mut pt_ref, mut sched_ref] (pids []int, nt int, gs int, ms int) nhttp.Response {
		mut r := nhttp.Response{}
		mut rp := &r
		admin_ref.run_serialized(fn [mut pt_ref, mut sched_ref, pids, nt, gs, ms, mut rp] () {
			unsafe { *rp = admin.admin_snapshot_create(mut pt_ref, mut sched_ref, pids, nt, gs, ms) }
		})
		return r
	}
	admin_st.snapshot_release_fn = fn [mut admin_ref, mut pt_ref] (sid int) nhttp.Response {
		mut r := nhttp.Response{}
		mut rp := &r
		admin_ref.run_serialized(fn [mut pt_ref, sid, mut rp] () {
			unsafe { *rp = admin.admin_snapshot_release(mut pt_ref, sid) }
		})
		return r
	}
	admin_st.snapshot_list_fn = fn [mut admin_ref, pt_ref] () nhttp.Response {
		mut r := nhttp.Response{}
		mut rp := &r
		admin_ref.run_serialized(fn [pt_ref, mut rp] () {
			unsafe { *rp = admin.admin_snapshot_list(pt_ref) }
		})
		return r
	}
	admin_st.kv_export_fn = fn [mut admin_ref, pt_ref] (snap_id int, job_id int) nhttp.Response {
		mut r := nhttp.Response{}
		mut rp := &r
		admin_ref.run_serialized(fn [pt_ref, snap_id, job_id, mut rp] () {
			unsafe { *rp = admin.admin_kv_export(pt_ref, snap_id, job_id) }
		})
		return r
	}
	admin_st.rollback_slot_save_fn = fn [mut admin_ref, mut pt_ref, mut sched_ref] (sid int, ms int, del []u64, tape []contracts.RecurrentTapeFrame) {
		admin_ref.run_serialized(fn [mut pt_ref, mut sched_ref, sid, ms, del, tape] () {
			admin.admin_rollback_slot_save(mut pt_ref, mut sched_ref, sid, ms, del, tape)
		})
	}
	admin_st.sleep_spill_fn = fn [mut admin_ref, mut gg_ref, mut pt_ref, mut mdl_ref] () (int, u64, bool) {
		mut sp, mut sb, mut g := 0, u64(0), false
		mut spp, mut sbp, mut gp := &sp, &sb, &g
		admin_ref.run_serialized(fn [mut gg_ref, mut pt_ref, mut mdl_ref, mut spp, mut sbp, mut gp] () {
			a, b, c := admin.admin_sleep_spill(mut gg_ref, mut pt_ref, mut mdl_ref)
			unsafe {
				*spp = a
				*sbp = b
				*gp = c
			}
		})
		return sp, sb, g
	}
	admin_st.wake_restore_fn = fn [mut admin_ref, mut gg_ref, mut pt_ref, mut mdl_ref] () (int, bool) {
		mut rp, mut g := 0, false
		mut rpp, mut gp := &rp, &g
		admin_ref.run_serialized(fn [mut gg_ref, mut pt_ref, mut mdl_ref, mut rpp, mut gp] () {
			a, b := admin.admin_wake_restore(mut gg_ref, mut pt_ref, mut mdl_ref)
			unsafe {
				*rpp = a
				*gp = b
			}
		})
		return rp, g
	}
	admin_st.cache_memory_fn = fn [mut admin_ref, pt_ref, sched_ref] () admin.CacheMemoryStats {
		mut cm := admin.CacheMemoryStats{}
		mut cmp := &cm
		admin_ref.run_serialized(fn [pt_ref, sched_ref, mut cmp] () {
			unsafe { *cmp = admin.admin_cache_memory(pt_ref, sched_ref) }
		})
		return cm
	}
	admin_st.release_snapshot_id_fn = fn [mut admin_ref, mut pt_ref] (sid int) {
		admin_ref.run_serialized(fn [mut pt_ref, sid] () {
			if pt_ref != unsafe { nil } && sid in pt_ref.snapshots {
				pt_ref.release_snapshot(sid)
			}
		})
	}
	admin_st.attach_snapshot_id_fn = fn [mut admin_ref, mut pt_ref] (sid int) (int, string) {
		mut n, mut e := 0, ''
		mut np, mut ep := &n, &e
		admin_ref.run_serialized(fn [mut pt_ref, sid, mut np, mut ep] () {
			a, b := admin.admin_attach_snapshot(mut pt_ref, sid)
			unsafe {
				*np = a
				*ep = b
			}
		})
		return n, e
	}
	admin_st.slot_save_fn = fn [mut admin_ref, mut pt_ref, mut sched_ref] (sid int, jidx int) (int, int, int, int, []string, int, []u64, [][]u8, []contracts.RecurrentTapeFrame, string) {
		mut sn, mut nt, mut gs, mut ms, mut dp := 0, 0, -1, -1, 0
		mut hs, mut pdh, mut pdp, mut tb, mut se := []string{}, []u64{}, [][]u8{}, []contracts.RecurrentTapeFrame{}, ''
		mut snp, mut ntp, mut gsp, mut msp, mut dpp := &sn, &nt, &gs, &ms, &dp
		mut hsp, mut pdhp, mut pdpp, mut tbp, mut sep := &hs, &pdh, &pdp, &tb, &se
		admin_ref.run_serialized(fn [mut pt_ref, mut sched_ref, sid, jidx, mut snp, mut ntp, mut gsp, mut msp, mut hsp, mut dpp, mut pdhp, mut pdpp, mut tbp, mut sep] () {
			a, b, c, d, e, f, g, h, i, j := admin.admin_slot_save(mut pt_ref, mut sched_ref, sid, jidx)
			unsafe {
				*snp = a
				*ntp = b
				*gsp = c
				*msp = d
				*hsp = e
				*dpp = f
				*pdhp = g
				*pdpp = h
				*tbp = i
				*sep = j
			}
		})
		return sn, nt, gs, ms, hs, dp, pdh, pdp, tb, se
	}
	admin_st.disk_persist_slot_pages_fn = fn [pt_ref] (hashes []u64, payloads [][]u8) (int, []u64, string) {
		return admin.admin_disk_persist_slot_pages(pt_ref, hashes, payloads)
	}
}
