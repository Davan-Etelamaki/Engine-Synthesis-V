// Scope: Security tests for distributed HMAC authentication defaults, key rotation, and URL pinning.
// Targets: new_distributed_cluster_controller, ClusterControlAuth, TcpStageLink.
// Invariants: Default controller has empty fail-closed secrets (no hardcoded keys),
//             [new, old] HMAC rotation verifies both new and previous keys in constant time,
//             and invalid/downgraded public_url values are rejected fail-closed.
module scheduler

import crypto.hmac
import crypto.sha256
import os

fn test_distributed_hmac_defaults_fail_closed_and_rotate() {
	mut ctrl := new_distributed_cluster_controller()
	assert ctrl.auth.secret == os.getenv('ESV_CLUSTER_HMAC_SECRET').trim_space()
	assert ctrl.stage_link.hmac_secret == os.getenv('ESV_STAGE_HMAC_SECRET').trim_space()
	assert ctrl.auth.secret != 'esv-local-cluster-hmac'
	assert ctrl.stage_link.hmac_secret != 'esv-local-stage-hmac'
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
}
