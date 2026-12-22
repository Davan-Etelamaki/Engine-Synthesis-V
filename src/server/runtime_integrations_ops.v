module server

import config
import crypto.rand
import draft
import model
import net.http
import os
import recovery
import scheduler
import substrate
import time

fn (mut h Handler) handle_runtime_observability(req http.Request, query map[string]string) http.Response {
	if req.method != .get && req.method != .post {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	if req.method == .post && req.data.trim_space().len > 0 {
		_ = decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}
	now_s := time.now().unix()
	now_ms := time.now().unix_milli()
	tmp_root := config.create_private_temp_dir('esv_runtime_obs') or {
		return err_resp(.internal_server_error, 'failed to create private temp dir: ${err}', 'runtime_dir_error')
	}
	defer {
		os.rmdir_all(tmp_root) or {}
	}

	// Recovery manager recent faults
	mut rec_mgr := recovery.new_recovery_manager(tmp_root)
	faults := rec_mgr.recent_faults(8)

	// GPU health probe + fault log
	fault_log_path := os.join_path(tmp_root, 'faults.log')
	fault_lines := substrate.read_fault_log(fault_log_path)
	mut probe := substrate.new_gpu_health_probe(5, 60, false, fault_log_path)
	probe.set_active_requests(0)
	stalled := probe.check_stall()

	// NVTX + StageProfiler + KernelCoverageWatchdog detailed JSON
	mut nvtx := substrate.new_nvtx_tracer(false)
	nvtx.push_range('runtime_observability')
	nvtx.pop_range()
	mut sp := substrate.new_stage_profiler(false)
	sp.record_longctx_sample(4096, 1200.0, 18.5)
	sp.record_tokenize_sample(512, 128, 42.0)
	prof_json := sp.summary_json()
	sp.reset()
	h.mu.@lock()
	wd_json := if h.kernel_watchdog != unsafe { nil } {
		h.kernel_watchdog.to_detailed_json()
	} else {
		wd := substrate.KernelCoverageWatchdog{}
		wd.to_detailed_json()
	}
	h.mu.unlock()

	// Enterprise auth: HotTokenStore, CIDR, HMAC session, login rate limiter, SPAKE2, SSH args, ScopedApiKeyStore
	ephem_http := (rand.bytes(16) or { return err_resp(.internal_server_error, 'CSPRNG failed', 'csprng_error') }).hex()
	ephem_metrics := (rand.bytes(16) or { return err_resp(.internal_server_error, 'CSPRNG failed', 'csprng_error') }).hex()
	ephem_hmac := (rand.bytes(16) or { return err_resp(.internal_server_error, 'CSPRNG failed', 'csprng_error') }).hex()
	pin_bytes := rand.bytes(4) or { return err_resp(.internal_server_error, 'CSPRNG failed', 'csprng_error') }
	pin_num := (u32(pin_bytes[0]) << 24 | u32(pin_bytes[1]) << 16 | u32(pin_bytes[2]) << 8 | u32(pin_bytes[3])) % 1_000_000
	ephem_pin := '${int(pin_num):06d}'
	token_file := os.join_path(tmp_root, 'http.token')
	write_slot_manifest_atomic(token_file, ephem_http) or {
		eprintln('[engine-synthesis] runtime_observability token write failed: ${err}')
		return err_resp(.internal_server_error, 'failed to write ephemeral token: ${err}', 'token_write_error')
	}
	mut token_store := substrate.new_hot_token_store(ephem_http, ephem_metrics)
	token_store.reload_http_token_from_file(token_file) or {
		eprintln('[engine-synthesis] runtime_observability token reload failed: ${err}')
		return err_resp(.internal_server_error, 'failed to reload ephemeral token: ${err}', 'token_reload_error')
	}
	metrics_tok_ok := token_store.verify_metrics_token(ephem_metrics)
	cidr_ok := substrate.cidr_allows_ip([]substrate.CidrRule{}, '127.0.0.1')
	signer := substrate.HmacCookieSigner{
		secret: ephem_hmac
	}
	cookie := signer.sign_session('admin', now_s + 300) or {
		eprintln('[engine-synthesis] runtime_observability sign_session failed: ${err}')
		return err_resp(.internal_server_error, 'failed to sign session cookie: ${err}', 'cookie_sign_error')
	}
	cookie_ok := signer.verify_session(cookie, now_s)
	mut login_lim := substrate.new_login_rate_limiter(10, 60)
	login_ok := login_lim.allow_attempt('127.0.0.1', now_s)
	client_nonce := (rand.bytes(8) or { return err_resp(.internal_server_error, 'CSPRNG failed', 'csprng_error') }).hex()
	server_nonce := (rand.bytes(8) or { return err_resp(.internal_server_error, 'CSPRNG failed', 'csprng_error') }).hex()
	pairing := substrate.Spake2PairingSession{
		pin_code:     ephem_pin
		client_nonce: client_nonce
		server_nonce: server_nonce
		service_name: 'esv-node'
		port:         8888
	}
	peer_commit := pairing.transcript_commitment() or {
		eprintln('[engine-synthesis] runtime_observability transcript_commitment failed: ${err}')
		return err_resp(.internal_server_error, 'failed to compute pairing commitment: ${err}', 'pairing_commit_error')
	}
	peer_ok := pairing.verify_peer_commitment(peer_commit)
	mdns_rec := pairing.mdns_service_record()
	ssh_args := substrate.build_engine_ctl_ssh_args('127.0.0.1', 'admin', 22, .status) or {
		eprintln('[engine-synthesis] runtime_observability build_engine_ctl_ssh_args failed: ${err}')
		return err_resp(.internal_server_error, 'failed to build ssh args: ${err}', 'ssh_args_error')
	}
	scoped_store := substrate.new_scoped_api_key_store()
	scoped_ok := scoped_store.authorize(query['api_key'] or { '' }, .read)

	// Telemetry hub, OTLP, power efficiency, expert heatmap, folded stacks, usage JSON, Grafana dashboard
	mut thub := substrate.new_telemetry_hub(64, []substrate.AlertRule{})
	tel_snap := h.get_telemetry_snapshot()
	kv_util_pct := if tel_snap.total_pages > 0 {
		f64(tel_snap.used_pages) * 100.0 / f64(tel_snap.total_pages)
	} else {
		0.0
	}
	hub_alerts := thub.ingest(substrate.NodeTelemetrySample{
		node_id:     'local'
		ts_unix:     now_s
		kv_util_pct: kv_util_pct
		active_reqs: tel_snap.sched_m.active_jobs
	})
	replayed_nodes := thub.replay_node('local', 0)
	otlp_json := substrate.format_otlp_json_batch([]substrate.OtlpSpan{}, 'engine-synthesis') or {
		'{}'
	}
	pwr := substrate.compute_power_efficiency(substrate.PowerSample{}, 100.0)
	eh := substrate.new_expert_heatmap(2, 8)
	eh_imb := eh.layer_imbalance_ratio(0)
	eh_ent := eh.layer_entropy_norm(0)
	folded := substrate.fold_stack_samples([]substrate.StackFrameSample{})
	usage_path := os.join_path(tmp_root, 'usage.json')
	_ = substrate.load_usage_json(usage_path) or { substrate.UsageLedger{} }
	grafana := substrate.generate_grafana_dashboard_json('engine-synthesis')

	// Draft server-side session pattern store + mmap store metrics
	mut sps := draft.new_session_pattern_store(60000, 16, 4, 64)
	_ = sps.ingest_turn('obs-session', [u32(1), u32(2), u32(3), u32(4)], now_ms)
	sps_draft := sps.query('obs-session', [u32(1), u32(2)], 4, f32(0.1), now_ms, []u32{})
	mut gs_hit := f64(0.0)
	mut epoch := u16(0)
	if h.store != unsafe { nil } {
		gs_hit = h.store.gs_hit_rate()
		if query['bump_epoch'] or { '' } == '1' {
			epoch = h.store.bump_epoch()
		}
	}

	os.rmdir_all(tmp_root) or {}

	return json_resp(.ok, '{"faults":${faults.len},"fault_lines":${fault_lines.len},"stalled":${stalled},"prof_len":${prof_json.len},"wd_len":${wd_json.len},"metrics_tok_ok":${metrics_tok_ok},"cidr_ok":${cidr_ok},"cookie_ok":${cookie_ok},"login_ok":${login_ok},"peer_ok":${peer_ok},"mdns_len":${mdns_rec.len},"ssh_args":${ssh_args.len},"scoped_ok":${scoped_ok},"hub_alerts":${hub_alerts.len},"replayed_nodes":${replayed_nodes.len},"otlp_len":${otlp_json.len},"tok_per_watt":${pwr.tok_per_watt:.4f},"eh_imb":${eh_imb:.4f},"eh_ent":${eh_ent:.4f},"folded":${folded.len},"grafana_len":${grafana.len},"sps_draft":${sps_draft.len},"gs_hit_rate":${gs_hit:.4f},"epoch":${epoch}}')
}

fn (mut h Handler) handle_runtime_stream_draft(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	mut do_reset := false
	if req.method == .post && req.data.trim_space().len > 0 {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if rv := m['reset_compat'] {
			do_reset = rv.bool()
		}
	}

	// Prompt logprobs + multimodal radix keys
	lps := gather_prompt_logprobs_from_logits([u32(0), u32(1)], 0, [
		[f32(1.0), 0.5],
		[f32(0.2), 1.5],
	], 2)
	rkeys := build_request_radix_keys_u64([u32(10), u32(11)], []model.ImageEmbedSpan{})

	if do_reset {
		return err_resp(.forbidden, 'reset_compat is disabled on live HTTP endpoints', 'forbidden')
	}

	// GDN draft window pool + co-located KV layout + fixed window context
	mut win_len := 0
	mut snap_count := i64(0)
	mut snap_restored := false
	if mut pool := new_gdn_draft_window_pool(2, 8, 4, 4, 4) {
		pool.write_tap(0, 0, [f32(1.0), 2.0, 3.0, 4.0]) or {}
		w := pool.read_window(0, 0, 1) or { []f32{} }
		win_len = w.len
		snap := pool.snapshot_slot(0) or { DraftWindowRingSlot{} }
		snap_count = i64(snap.written_pos.len)
		if snap.ring_rows > 0 {
			snap_restored = true
			pool.restore_slot(1, snap) or {
				eprintln('[engine-synthesis] runtime draft pool restore_slot failed: ${err}')
				snap_restored = false
			}
		}
	}
	coloc := attach_draft_kv_layers(TargetKvGroupSpec{
		full_layers:  4
		swa_layers:   4
		swa_window:   512
		num_kv_heads: 4
		head_dim:     64
	}, DraftKvAppendSpec{
		draft_full_layers: 1
		draft_swa_layers:  1
		draft_window:      64
		num_kv_heads:      4
		head_dim:          64
	}) or { CoLocatedKvLayout{} }
	fwc := build_fixed_window_context([0, 4], 4) or { FixedWindowContext{} }

	// Bounded stream holdback parser + stream detokenize manager
	_ = new_bounded_stream_holdback_parser(StreamHoldbackConfig{})
	mut sdm := new_stream_detokenize_manager()
	vocab := if h.vocab_strs.len > 0 { h.vocab_strs } else { ['hello', ' world'] }
	delta := sdm.feed_token('rt-stream-1', u32(0), vocab)
	active_before := sdm.active_count()
	discarded := sdm.discard('rt-stream-1')
	active_after := sdm.active_count()

	return json_resp(.ok, '{"prompt_logprobs":${lps.len},"radix_keys":${rkeys.len},"win_len":${win_len},"snap_count":${snap_count},"snap_restored":${snap_restored},"coloc_total_layers":${coloc.total_swa_layers},"fwc_len":${fwc.positions.len},"delta":${jstr(delta)},"active_before":${active_before},"discarded":${discarded},"active_after":${active_after}}')
}

fn (mut h Handler) handle_runtime_scheduler(req http.Request) http.Response {
	if req.method != .post && req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
	}
	if req.method == .post && req.data.trim_space().len > 0 {
		_ = decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}
	now_s := time.now().unix()
	tmp_root := config.create_private_temp_dir('esv_runtime_sched') or {
		return err_resp(.internal_server_error, 'failed to create private temp dir: ${err}', 'runtime_dir_error')
	}
	defer {
		os.rmdir_all(tmp_root) or {}
	}

	// ClusterControlAuth + host PSI memory
	ephem_cluster := (rand.bytes(16) or { return err_resp(.internal_server_error, 'CSPRNG failed', 'csprng_error') }).hex()
	mut auth := scheduler.ClusterControlAuth{
		secret: ephem_cluster
	}
	mac := auth.sign_command('status', 'n-1', now_s)
	cmd_ok := auth.verify_command('status', 'n-1', now_s, now_s, mac)
	psi := scheduler.read_host_psi_memory()

	// Scratch Scheduler & OwnerLoop inspection (isolated from live serving loop)
	mut scratch_sched := scheduler.new_scheduler(h.cfg_store, h.store, h.pt)
	scratch_sched.set_dry_run_accept_cap(4)
	scratch_sched.set_ev_draft_enabled(true)
	throttle := scratch_sched.should_throttle_prefix_admission(f32(0.5))
	parked := scratch_sched.is_job_parked_on_prefix(1)
	scratch_sched.recover_cuda_graphs()
	_ = scratch_sched.recover_mmap_store(os.join_path(tmp_root, 'mmap.bin'), 64) or { '' }
	rstats := scratch_sched.recovery_stats()
	scratch_sched.clear_forward_fn()
	scratch_sched.clear_forward_batch_fn()
	free_boundary := if h.pt != unsafe { nil } {
		scheduler.free_pages_at_boundary_for_sched(h.pt, []scheduler.Job{})
	} else {
		0
	}

	mut ol := scheduler.new_owner_loop(&scratch_sched, .off)
	ol.set_admission_fn(fn (_ctx &scheduler.StepCtx) []int {
		return []int{}
	})
	debt := ol.preemption_debt()
	ctrl_exec := ol.control_jobs_executed()
	ov_stats := ol.overlap_stats()
	_ = ol.submit_control_job(scheduler.ControlJob{
		kind:          .prefill_prefix
		prefix_tokens: [u32(1), u32(2)]
	}) or { scheduler.ControlJobResult{} }
	ol.preempt(9999)

	// SHM disruptor ring + cluster topology + required consumer supervisor
	mut pub_seq := u64(0)
	mut got_slot := false
	if mut ring := scheduler.new_shm_disruptor_ring(8, 64, 1) {
		pub_seq = ring.try_publish([u8(1), 2, 3, 4]) or { u64(0) }
		if _ := ring.try_consume(0) {
			got_slot = true
		}
	}
	mut topo_ok := false
	if _ := scheduler.new_shm_cluster_topology(2, 8, 8, 64) {
		topo_ok = true
	}
	mut sup_shut := false
	if mut sup := scheduler.new_required_consumer_supervisor(1, 0, scheduler.RequiredConsumerLivenessConfig{}) {
		_ = sup.evaluate_blocked(1, [i64(0)], 10) or { scheduler.LivenessEvalResult{} }
		sup_shut = sup.is_shutdown_triggered()
	}

	// GPU budget ledger + sparse block gate + scratch pool + zero-copy view + counters + DST broadcast oracle
	ledger_dir := os.join_path(tmp_root, 'ledger')
	os.mkdir_all(ledger_dir) or {}
	mut reclaimed_orphans := u64(0)
	if mut ledger := scheduler.new_gpu_budget_ledger(ledger_dir, '0000:01:00.0', u64(1024 * 1024),
		4)
	{
		if fd := ledger.try_acquire_pool_lease(0) {
			gk1 := scheduler.GrantKey{
				dev: 1
				ino: 100
			}
			gk2 := scheduler.GrantKey{
				dev: 1
				ino: 101
			}
			if _ := ledger.begin_pending_grant(0, gk1, u64(4096)) {
				ledger.commit_pending_grant(0, gk1) or {
					eprintln('[engine-synthesis] runtime ledger commit_pending_grant failed: ${err}')
				}
			}
			ledger.begin_pending_grant(0, gk2, u64(4096)) or {}
			ledger.abort_pending_grant(0, gk2) or {}
			ledger.release_charged(0, u64(4096)) or {}
			scheduler.release_pool_lease_fd(fd)
		}
		reclaimed_orphans = ledger.recalibrate_reclaim_orphans() or { u64(0) }
	}
	sbg := scheduler.evaluate_sparse_block_gate(512, 64, 4, 256, 32) or {
		scheduler.SparseBlockGateDecision{}
	}
	spool := scheduler.new_power_of_two_scratch_pool()
	free_b0 := spool.free_count(0)
	mut view_b0 := u8(0)
	if zview := scheduler.new_zero_copy_slice_view([u8(7), 8, 9, 10, 11, 12, 13, 14],
		0, 8, 8)
	{
		view_b0 = zview.read_byte(0) or { u8(0) }
	}
	mut ctr_val := u64(0)
	mut ctr_lbl := ''
	if mut ctab := scheduler.new_counters_table(4) {
		ctab.register_counter(0, 1, 0, 'runtime_ops') or {}
		_ = ctab.add_relaxed(0, 1)
		ctr_val = ctab.load_relaxed(0)
		ctr_lbl = ctab.label_of(0)
	}
	payload := scheduler.dst_generate_payload(1, 16, 42)
	mut oracle_violations := 0
	if mut oracle := scheduler.new_broadcast_message_oracle(1, 1) {
		oracle.record_publish(1, payload, u64(now_s))
		oracle.record_observe(0, 1, 1, payload)
		oracle_violations = oracle.verify_complete().len
	}

	os.rmdir_all(tmp_root) or {}

	return json_resp(.ok, '{"cmd_ok":${cmd_ok},"psi_some_avg10":${psi.some_avg10:.2f},"throttle":${throttle},"parked":${parked},"faults_contained":${rstats.total_faults},"free_boundary":${free_boundary},"preemption_debt":${debt},"ctrl_exec":${ctrl_exec},"overlap_rounds":${ov_stats.total_rounds},"pub_seq":${pub_seq},"got_slot":${got_slot},"topo_ok":${topo_ok},"sup_shut":${sup_shut},"reclaimed_orphans":${reclaimed_orphans},"sparse_enable":${sbg.requires_block_ranking},"free_b0":${free_b0},"view_b0":${view_b0},"ctr_val":${ctr_val},"ctr_lbl":${jstr(ctr_lbl)},"oracle_violations":${oracle_violations}}')
}

fn (mut m ServerMetrics) record_step_us_ema(fwd_us f64, commit_us f64, aux_us f64, draft_us f64) {
	m.mu.@lock()
	m.step_fwd_us = if m.step_fwd_us <= 0 { fwd_us } else { m.step_fwd_us * 0.8 + fwd_us * 0.2 }
	m.step_commit_us = if m.step_commit_us <= 0 {
		commit_us
	} else {
		m.step_commit_us * 0.8 + commit_us * 0.2
	}
	m.step_aux_us = if m.step_aux_us <= 0 { aux_us } else { m.step_aux_us * 0.8 + aux_us * 0.2 }
	m.step_draft_us = if m.step_draft_us <= 0 {
		draft_us
	} else {
		m.step_draft_us * 0.8 + draft_us * 0.2
	}
	m.mu.unlock()
}

fn (mut m ServerMetrics) sync_dflash_metrics(d &model.DFlashDrafter) {
	m.mu.@lock()
	m.dflash_drafts_total = d.total_drafts
	m.dflash_trimmed_tokens_total = d.trimmed_tokens
	m.dflash_ctx_kv_appends_total = d.ctx_kv_appends
	m.dflash_lm32k_active = if d.draft_short_vocab > 0 { 1 } else { 0 }
	m.dflash_block2_chains_total = d.total_block2_chains
	if d.total_drafts > 0 {
		m.dflash_avg_draft_us = d.total_draft_us / f64(d.total_drafts)
	}
	m.mu.unlock()
}
