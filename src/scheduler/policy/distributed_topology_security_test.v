// Scope: Security tests for distributed HMAC authentication defaults, key rotation, and URL pinning.
// Targets: new_distributed_cluster_controller, ClusterControlAuth, TcpStageLink.
// Invariants: Default controller has empty fail-closed secrets (no hardcoded keys),
//             [new, old] HMAC rotation verifies both new and previous keys in constant time,
//             and invalid/downgraded public_url values are rejected fail-closed.
module policy

import crypto.hmac
import crypto.sha256

fn test_distributed_hmac_defaults_fail_closed_and_rotate() {
	prev_cluster, prev_stage := get_distributed_auth_config()
	defer {
		set_distributed_auth_config(prev_cluster, prev_stage)
	}
	set_distributed_auth_config(ClusterAuthConfig{}, StageAuthConfig{})
	mut ctrl := new_distributed_cluster_controller()
	assert ctrl.auth.secret == ''
	assert ctrl.stage_link.hmac_secret == ''
	assert ctrl.auth.secret != 'esv-local-cluster-hmac'
	assert ctrl.stage_link.hmac_secret != 'esv-local-stage-hmac'
	// Explicit typed auth config injection populates both cluster and stage links.
	set_distributed_auth_config(ClusterAuthConfig{
		secret:      'cluster-cur-test'
		prev_secret: 'cluster-prev-test'
		key_id:      'ck2'
	}, StageAuthConfig{
		hmac_secret:      'stage-cur-test'
		prev_hmac_secret: 'stage-prev-test'
		key_id:           'sk2'
	})
	mut ctrl_cfg := new_distributed_cluster_controller()
	assert ctrl_cfg.auth.secret == 'cluster-cur-test'
	assert ctrl_cfg.auth.prev_secret == 'cluster-prev-test'
	assert ctrl_cfg.auth.key_id == 'ck2'
	assert ctrl_cfg.auth.prev_key_id == 'previous'
	prev_init_mac := hmac.new('cluster-prev-test'.bytes(), 'drain|nonce-prev-init|1000'.bytes(),
		sha256.sum, sha256.block_size).hex()
	assert ctrl_cfg.auth.verify_command('drain', 'nonce-prev-init', 1000, 1005, prev_init_mac)
	assert ctrl_cfg.stage_link.hmac_secret == 'stage-cur-test'
	assert ctrl_cfg.stage_link.prev_hmac_secret == 'stage-prev-test'
	assert ctrl_cfg.stage_link.key_id == 'sk2'
	ctrl_direct := new_distributed_cluster_controller_with_auth(ClusterAuthConfig{
		secret: 'direct-cluster-test'
	}, StageAuthConfig{
		hmac_secret: 'direct-stage-test'
	})
	assert ctrl_direct.auth.secret == 'direct-cluster-test'
	assert ctrl_direct.auth.key_id == 'primary'
	assert ctrl_direct.stage_link.hmac_secret == 'direct-stage-test'
	assert ctrl_direct.stage_link.key_id == 'primary'
	// Empty secret must fail closed for both signing and verification.
	mut empty_auth := ClusterControlAuth{}
	assert empty_auth.sign_command('reload', 'n1', 100) == ''
	assert !empty_auth.verify_command('reload', 'n1', 100, 100, 'deadbeef')

	// Key rotation: sign with old key, rotate to new key, verify old then new.
	mut auth := ClusterControlAuth{
		secret:       'old-cluster-secret-v1'
		key_id:       'k1'
		max_skew_sec: 30
	}
	mac_old := auth.sign_command('drain', 'nonce-old', 1000)
	assert mac_old.len == 64
	auth.rotate_secret('new-cluster-secret-v2', 'k2') or { panic(err) }
	assert auth.key_id == 'k2'
	assert auth.prev_key_id == 'k1'
	assert auth.verify_command('drain', 'nonce-old', 1000, 1005, mac_old)
	mac_new := auth.sign_command('drain', 'nonce-new', 1000)
	assert mac_new != mac_old
	assert auth.verify_command('drain', 'nonce-new', 1000, 1005, mac_new)
	assert !auth.verify_command('drain', 'nonce-bad', 1000, 1005, '00'.repeat(32))
	if _ := auth.rotate_secret('   ', 'k3') {
		assert false, 'empty secret rotation must fail closed'
	}

	// TcpStageLink rotation & public_url validation.
	mut link := TcpStageLink{
		lo_layer:    0
		hi_layer:    16
		stage_epoch: 3
		hmac_secret: 'stage-old-v1'
		key_id:      's1'
		public_url:  'https://stage.example.com:9443'
	}
	link.validate_public_url() or { panic('valid https public_url must pass: ${err}') }
	link.public_url = 'ftp://evil.example/stage'
	if _ := link.validate_public_url() {
		assert false, 'non-http(s) public_url must be rejected'
	}
	old_frame_mac := link.sign_stage_frame(10, 'phash-10')
	link.prev_hmac_secret = link.hmac_secret
	link.prev_key_id = link.key_id
	link.hmac_secret = 'stage-new-v2'
	link.key_id = 's2'
	assert link.verify_and_sync_peer(10, 'phash-10', old_frame_mac)
	new_frame_mac := hmac.new('stage-new-v2'.bytes(), '0:16:3:11:phash-11'.bytes(), sha256.sum,
		sha256.block_size).hex()
	assert link.verify_and_sync_peer(11, 'phash-11', new_frame_mac)
	assert !link.verify_and_sync_peer(12, 'phash-12', 'ff'.repeat(32))

	mut cluster := DistributedClusterController{}
	_ = cluster.on_request_admit(u64(42), 16, 128, 100)
	_ = cluster.on_replica_fault(0)
	_ = cluster.on_vram_pressure(1024, 'm', 100)
	_ = cluster.check_kv_p2p_offload(0, 4096)
	assert !cluster.sync_stage_peer(1, 'ph', '00')
}

fn test_stage_link_auth_seq_guard_and_replica_arena_failover() {
	mut link := TcpStageLink{
		lo_layer:      0
		hi_layer:      16
		stage_epoch:   1
		hmac_secret:   'sec-stage-seq-test'
		authenticated: true
		cache_seq_ver: 10
		peer_seq_ver:  0
	}
	mac9 := link.sign_stage_frame(9, 'p9')
	mac10 := link.sign_stage_frame(10, 'p10')
	assert !link.verify_and_sync_peer(9, 'p9', mac9)
	assert link.verify_and_sync_peer(10, 'p10', mac10)

	// Unauthenticated link ignores stale cache_seq_ver when peer_seq_ver is 0.
	link.authenticated = false
	link.cache_seq_ver = 10
	link.peer_seq_ver = 0
	assert link.verify_and_sync_peer(9, 'p9', mac9)

	// Authenticated link still enforces peer_seq_ver even when cache_seq_ver is 0.
	link.authenticated = true
	link.cache_seq_ver = 0
	link.peer_seq_ver = 10
	assert !link.verify_and_sync_peer(9, 'p9', mac9)

	// ReplicaNode.shm_arena_ver mismatch triggers failover until auto-heal refreshes it.
	mut re := new_replica_engine([0], 2)
	re.max_restarts = 2
	r1 := re.route_request(u64(0x11))
	assert !r1.used_failover && !r1.used_prefix_hit && r1.replica_id == 0 && !re.failover_active
	r2 := re.route_request(u64(0x11))
	assert !r2.used_failover && r2.used_prefix_hit && r2.replica_id == 0
	r2b := re.route_request(u64(0x22))
	assert !r2b.used_failover && !r2b.used_prefix_hit && r2b.replica_id == 0
	r2c := re.route_request(u64(0x22))
	assert !r2c.used_failover && r2c.used_prefix_hit && r2c.replica_id == 0

	re.shm_arena_version = 2
	rf := re.route_request(u64(0x11))
	assert rf.used_failover && rf.replica_id == -1 && re.failover_active

	assert re.mark_fault_and_auto_heal(0)
	assert re.replicas[0].shm_arena_ver == 2
	// Arena version bump cleared stale pre-bump prefixes and clears failover_active on recovery.
	r3 := re.route_request(u64(0x11))
	assert !r3.used_failover && !r3.used_prefix_hit && r3.replica_id == 0 && !re.failover_active
	r4 := re.route_request(u64(0x11))
	assert !r4.used_failover && r4.used_prefix_hit && r4.replica_id == 0
	r5 := re.route_request(u64(0x22))
	assert !r5.used_failover && !r5.used_prefix_hit && r5.replica_id == 0

	// Same arena version heal preserves warm prefixes (kills != -> == on warm_prefixes.clear()).
	assert re.mark_fault_and_auto_heal(0)
	r6 := re.route_request(u64(0x11))
	assert !r6.used_failover && r6.used_prefix_hit && r6.replica_id == 0

	// Warm route while failover_active=true suppresses stale prefix hit and clears failover_active.
	re.failover_active = true
	r7 := re.route_request(u64(0x11))
	assert !r7.used_failover && !r7.used_prefix_hit && r7.replica_id == 0 && !re.failover_active
	r8 := re.route_request(u64(0x11))
	assert !r8.used_failover && r8.used_prefix_hit && r8.replica_id == 0
}
