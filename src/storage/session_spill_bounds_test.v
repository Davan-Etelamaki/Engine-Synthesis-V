// Adversarial memory-bound tests for SessionSpillVault in storage module.
// Verifies strict session count, block count, and compressed byte caps across
// multi-thousand spill operations without unbounded map growth.
module storage

fn test_session_spill_vault_enforces_session_and_block_caps() {
	mut vault := new_session_spill_vault('')
	vault.max_sessions = 32
	vault.max_blocks = 48
	vault.max_block_bytes = 64 * 1024

	for i in 0 .. 1200 {
		mut blk := []u8{len: 256}
		for j in 0 .. 256 {
			blk[j] = u8((i * 31 + j * 17) & 0xff)
		}
		_ = vault.spill_session(SessionSpillInput{
			session_id:        'sess_${i}'
			model_fingerprint: 'fp_v1'
			token_ids:         [u32(i), u32(i + 1)]
			blocks:            [blk]
		}) or { panic(err) }
		assert vault.sessions.len <= 32
		assert vault.block_store.len <= 48
		assert vault.block_store_bytes <= 64 * 1024
	}
	assert vault.sessions.len == 32
	assert vault.block_store.len <= 48
	assert vault.block_store_bytes <= 64 * 1024
}
