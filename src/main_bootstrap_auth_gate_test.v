// Startup non-loopback auth-gate regression tests: config-file api_key (the
// effective key Handler.active_api_key prefers) must satisfy the boot gate,
// while an unauthenticated non-loopback bind must still refuse.
module main

import config
import contracts
import cuda
import es_cli
import kv.core as kv_core
import net
import os
import scheduler
import scheduler.core as sched_core
import server.http as srv_http
import server.image_routes
import server.infra as srv_infra
import server.security
import sync
import sync.stdatomic
import time

fn test_bootstrap_non_loopback_bind_accepts_config_file_api_key_only() {
	mut store := config.new_config_store(config.RuntimeConfig{})
	store.update_knobs({
		'api_key': 'cfg-only-secret-value'
	}) or { panic('update_knobs(api_key) failed: ${err}') }
	snap := store.snapshot()
	assert snap.api_key == 'cfg-only-secret-value'
	// opts.api_key stays empty (no CLI flag, env var, or token file).
	opts_api_key := ''
	scoped_env := ''
	// Token store derived from the effective config key mirrors boot setup.
	token_store := security.new_hot_token_store(snap.api_key, snap.metrics_token)
	assert token_store.http_token_hash.len > 0
	assert bootstrap_has_configured_auth(snap.api_key, opts_api_key, false, token_store.http_token_hash,
		scoped_env)
	assert !bootstrap_refuses_insecure_bind('0.0.0.0', bootstrap_has_configured_auth(snap.api_key,
		opts_api_key, false, token_store.http_token_hash, scoped_env))
	// The config-file key alone counts even without a precomputed token hash.
	assert bootstrap_has_configured_auth(snap.api_key, '', false, '', '')
	assert !bootstrap_refuses_insecure_bind('0.0.0.0', bootstrap_has_configured_auth(snap.api_key, '', false,
		'', ''))
	assert !bootstrap_refuses_insecure_bind('::', bootstrap_has_configured_auth(snap.api_key, '', false, '', ''))
	assert !bootstrap_refuses_insecure_bind('203.0.113.25', bootstrap_has_configured_auth(snap.api_key, '', false,
		'', ''))
}

fn test_bootstrap_non_loopback_bind_still_refuses_without_auth() {
	// No config key, no opts key, no scoped store, no token hash, no env.
	assert !bootstrap_has_configured_auth('', '', false, '', '')
	assert bootstrap_refuses_insecure_bind('0.0.0.0', false)
	assert bootstrap_refuses_insecure_bind('::', false)
	assert bootstrap_refuses_insecure_bind('203.0.113.25', false)
	assert bootstrap_refuses_insecure_bind('example.internal', false)
	// Whitespace-only scoped-auth env does not count as configured auth.
	assert !bootstrap_has_configured_auth('', '', false, '', '   \t ')
	assert bootstrap_refuses_insecure_bind('0.0.0.0', bootstrap_has_configured_auth('', '', false, '', '   \t '))

	// Loopback binds never require auth.
	for host in ['127.0.0.1', '::1', 'localhost', ' LocalHost ', ' 127.0.0.1 '] {
		assert bootstrap_bind_host_is_loopback(host)
		assert !bootstrap_refuses_insecure_bind(host, false)
	}
	for host in ['0.0.0.0', '::', '203.0.113.1'] {
		assert !bootstrap_bind_host_is_loopback(host)
	}
}

fn test_bootstrap_non_loopback_bind_accepts_each_auth_source() {
	// CLI/env/token-file key.
	assert !bootstrap_refuses_insecure_bind('0.0.0.0', bootstrap_has_configured_auth('', 'cli-secret',
		false, '', ''))
	// Scoped API key store.
	assert !bootstrap_refuses_insecure_bind('0.0.0.0', bootstrap_has_configured_auth('', '', true, '', ''))
	// Token store hash (e.g. config api_key or ESV_HTTP_TOKEN_FILE reload).
	assert !bootstrap_refuses_insecure_bind('0.0.0.0', bootstrap_has_configured_auth('', '', false,
		security.sha256_hex_str('token-file-secret'), ''))
	// ESV_SCOPED_API_KEYS env content (trimmed).
	assert !bootstrap_refuses_insecure_bind('0.0.0.0', bootstrap_has_configured_auth('', '', false, '',
		' read:abc '))
}

fn test_bootstrap_kld_ref_path_requested_boundary() {
	// Empty and whitespace-only --ref values must be treated as absent.
	assert !kld_ref_path_requested('')
	assert !kld_ref_path_requested('   \t\n')
	assert kld_ref_path_requested('/tmp/kld-ref.bin')
	assert kld_ref_path_requested('  /tmp/kld-ref.bin  ')
}

fn test_bootstrap_kld_resolve_eval_ids_boundary() {
	// Tokenizer/corpus ids win whenever present; --ref must never overwrite them.
	assert kld_resolve_eval_ids([u32(10), 20], [u32(1), 2, 3]) == [u32(10), 20]
	assert kld_resolve_eval_ids([u32(4), 5], [u32(9), 8]) == [u32(4), 5]
	assert kld_resolve_eval_ids([u32(7)], [u32(1), 2]) == [u32(7)]
	// Empty eval ids fall back only when the ref file has >= 2 ids (inclusive).
	assert kld_resolve_eval_ids([]u32{}, [u32(1), 2]) == [u32(1), 2]
	assert kld_resolve_eval_ids([]u32{}, [u32(1), 2, 3]) == [u32(1), 2, 3]
	// Fewer than 2 ref ids cannot provide the required >= 2 token eval set.
	assert kld_resolve_eval_ids([]u32{}, [u32(1)]).len == 0
	assert kld_resolve_eval_ids([]u32{}, []u32{}).len == 0
}

fn test_security_env_overrides_rotation_named_keys_and_socket_family() {
	mut store := security.new_hot_token_store('initial-key', '')
	wkey := 'wkey-0123456789abcdef0123456789ab'
	rkey := 'rkey-0123456789abcdef0123456789ab'
	apply_security_env_overrides(mut store, 'new-rot-key, old-rot-key', 'ops-w=${wkey}',
		'ops-r=${rkey}', '2') or { panic('valid overrides rejected: ${err}') }
	assert store.verify_http_token('new-rot-key')
	assert store.verify_http_token('old-rot-key')
	assert !store.verify_http_token('initial-key')
	assert store.has_named_admin_keys()
	w_ok, w_name := store.verify_named_admin_key(wkey, true)
	assert w_ok && w_name == 'ops-w'
	r_ro, r_name := store.verify_named_admin_key(rkey, false)
	assert r_ro && r_name == 'ops-r'
	r_wr, _ := store.verify_named_admin_key(rkey, true)
	assert !r_wr

	// Empty rotation entry, malformed key, short key, and AF_VSOCK (40) must fail closed.
	mut bad := security.new_hot_token_store('k', '')
	if _ := apply_security_env_overrides(mut bad, 'a,,b', '', '', '') {
		assert false, 'empty rotation entry must fail'
	}
	if _ := apply_security_env_overrides(mut bad, '', 'missing-eq', '', '') {
		assert false, 'malformed admin key entry must fail'
	}
	if _ := apply_security_env_overrides(mut bad, '', 'short=too-short-key', '', '') {
		assert false, 'short named admin key must fail'
	}
	if _ := apply_security_env_overrides(mut bad, '', '', '', '${security.af_vsock_family}') {
		assert false, 'AF_VSOCK socket family must fail closed'
	}
	if _ := apply_security_env_overrides(mut bad, '', '', '', 'not-an-int') {
		assert false, 'non-integer socket family must fail closed'
	}
	assert security.seccomp_af_vsock_deny_rule_json().contains('"SCMP_ACT_ERRNO"')
}

fn test_should_clamp_nemochonk_boot_slots_matrix() {
	assert should_clamp_nemochonk_boot_slots(false, true, 98)
	assert !should_clamp_nemochonk_boot_slots(true, true, 98)
	assert !should_clamp_nemochonk_boot_slots(false, false, 98)
	assert !should_clamp_nemochonk_boot_slots(false, true, 0)
}

fn test_w8c2_05_signal_shutdown_all_before_conn_drain() {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	conn_jobs := chan &TcpConnJob{cap: 1}
	fast_jobs := chan &TcpConnJob{cap: 1}
	watchdog_stop := chan bool{cap: 1}
	watchdog_done := chan bool{cap: 1}
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv_core.new_page_table(4, 16, false, false)
	mut sched := scheduler.new_scheduler(cs, unsafe { nil }, &pt)
	mut ol := sched_core.new_owner_loop(&sched, .continuous)
	ol.start()
	mut h := srv_http.Handler{
		cfg_store:    cs
		sched:        &sched
		owner:        ol
		metrics:      &srv_infra.ServerMetrics{}
		loop_breaker: contracts.LoopBreakerPort(&srv_infra.UnwiredLoopBreaker{})
	}
	mut conn_wg := sync.new_waitgroup()
	// Hold conn_wg open to simulate a stalled client connection during shutdown.
	conn_wg.add(1)
	t0 := time.sys_mono_now()
	plan := signal_shutdown_all(mut listener, conn_jobs, fast_jobs, mut h, mut conn_wg,
		watchdog_stop, watchdog_done)
	elapsed_ms := (time.sys_mono_now() - t0) / 1_000_000
	assert elapsed_ms < 250, 'signal_shutdown_all blocked before conn_wg drain: ${elapsed_ms}ms'
	assert stdatomic.load_u64(&h.rss_watchdog_stopping) == 1
	assert image_routes.is_image_gen_interrupted(mut h.image_st)
	mut wd_got := false
	select {
		_ := <-watchdog_stop {
			wd_got = true
		}
		else {
		}
	}
	assert wd_got, 'watchdog_stop must be signaled immediately'
	assert plan.has_owner
	assert await_done(plan.owner_done, 4 * time.second, '', 'owner stop timed out')
	// Releasing stalled connection completes conn_wg drain cleanly.
	conn_wg.done()
	assert await_done(plan.wg_done, 2 * time.second, '', 'conn_wg drain timed out')

	// Nil image_st must not panic during shutdown signaling.
	mut listener2 := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	mut h_nil := srv_http.Handler{
		cfg_store:    cs
		sched:        &sched
		image_st:     unsafe { nil }
		metrics:      &srv_infra.ServerMetrics{}
		loop_breaker: contracts.LoopBreakerPort(&srv_infra.UnwiredLoopBreaker{})
	}
	mut wg2 := sync.new_waitgroup()
	_ = signal_shutdown_all(mut listener2, chan &TcpConnJob{cap: 1}, chan &TcpConnJob{cap: 1},
		mut h_nil, mut wg2, chan bool{cap: 1}, chan bool{cap: 1})
	assert stdatomic.load_u64(&h_nil.rss_watchdog_stopping) == 1
}

fn test_check_serve_watchdogs_stall_fatal_matrix() {
	sec_ns := i64(1_000_000_000)
	parent_pid := os.getppid()
	mut lifeline := es_cli.new_lifeline_watchdog(parent_pid)

	// (a) Elapsed < stall_fatal_s (120s -> fatal at 360s) only warns and returns (true, false).
	mut p_warn := cuda.new_gpu_health_probe(1, 120, true, '')
	p_warn.set_active_requests(41)
	p_warn.set_activity_ns(time.now().unix_nano() - 150 * sec_ns)
	keep_a, fatal_a := check_serve_watchdogs(mut p_warn, mut lifeline, parent_pid)
	assert keep_a && !fatal_a

	// (b) Progress resets stall timer cleanly and restores healthy status.
	p_warn.record_activity()
	assert p_warn.snapshot().status == .healthy
	keep_b, fatal_b := check_serve_watchdogs(mut p_warn, mut lifeline, parent_pid)
	assert keep_b && !fatal_b

	// (c) exit_on_dead=false never exits fatally even well past stall_fatal_s (60s -> 180s).
	mut p_noexit := cuda.new_gpu_health_probe(1, 60, false, '')
	p_noexit.set_active_requests(41)
	p_noexit.set_activity_ns(time.now().unix_nano() - 250 * sec_ns)
	keep_c, fatal_c := check_serve_watchdogs(mut p_noexit, mut lifeline, parent_pid)
	assert keep_c && !fatal_c

	// (d) exit_on_dead=true && elapsed_s >= stall_fatal_s && active_requests > 0 returns (false, true).
	mut p_fatal := cuda.new_gpu_health_probe(1, 60, true, '')
	p_fatal.set_active_requests(41)
	p_fatal.set_activity_ns(time.now().unix_nano() - 190 * sec_ns)
	keep_d, fatal_d := check_serve_watchdogs(mut p_fatal, mut lifeline, parent_pid)
	assert !keep_d && fatal_d
	assert p_fatal.snapshot().status == .stalled

	// Zero active requests never triggers stall-fatal exit.
	p_fatal.set_active_requests(0)
	keep_z, fatal_z := check_serve_watchdogs(mut p_fatal, mut lifeline, parent_pid)
	assert keep_z && !fatal_z

	// (e) Mismatched parent lifeline_ppid (> 1) triggers exit with stall_fatal=false.
	dead_ppid := parent_pid + 1
	mut lost_lifeline := es_cli.new_lifeline_watchdog(dead_ppid)
	keep_e, fatal_e := check_serve_watchdogs(mut p_fatal, mut lost_lifeline, dead_ppid)
	assert !keep_e && !fatal_e
	assert lost_lifeline.tripped
}
