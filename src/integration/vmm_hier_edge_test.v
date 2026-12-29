// Adversarial negative and error-path tests for KV VMM transactions,
// hierarchical retrieval policies, value block indexing, and loop pass pools.
// Verifies fail-closed error handling for invalid dimensions, overflows,
// non-finite values, mismatched lengths, and out-of-bounds indices.
// Does not modify production state or require GPU hardware.
module integration

import kv.alloc
import kv.codecs
import kv.gdn
import math

fn test_vmm_atomic_tx_validation_edge_cases() {
	// checked_transaction_bytes: num_layers <= 0.
	for bad_layers in [0, -1, -8] {
		if _ := alloc.checked_transaction_bytes(bad_layers, alloc.default_vmm_page_bytes) {
			assert false, 'expected error for num_layers=${bad_layers}'
		}
	}
	// checked_transaction_bytes: page_bytes == 0.
	if _ := alloc.checked_transaction_bytes(4, 0) {
		assert false, 'expected error for page_bytes=0'
	}
	// checked_transaction_bytes: u64 overflow.
	if _ := alloc.checked_transaction_bytes(2, max_u64) {
		assert false, 'expected error for byte-size overflow (2 * max_u64)'
	}
	if _ := alloc.checked_transaction_bytes(2, (max_u64 / 2) + 1) {
		assert false, 'expected error for byte-size overflow boundary'
	}

	// new_vmm_atomic_tx_pool invalid args.
	if _ := alloc.new_vmm_atomic_tx_pool(0, 8, 4096, 65536, 1, 2) {
		assert false, 'expected error for num_layers=0'
	}
	if _ := alloc.new_vmm_atomic_tx_pool(-2, 8, 4096, 65536, 1, 2) {
		assert false, 'expected error for num_layers=-2'
	}
	if _ := alloc.new_vmm_atomic_tx_pool(2, 8, 0, 65536, 1, 2) {
		assert false, 'expected error for page_bytes=0'
	}
	if _ := alloc.new_vmm_atomic_tx_pool(2, 8, max_u64, max_u64, 1, 2) {
		assert false, 'expected error for pool byte-size overflow'
	}
	for bad_max in [0, -1, -5] {
		if _ := alloc.new_vmm_atomic_tx_pool(2, bad_max, 4096, 65536, 0, 1) {
			assert false, 'expected error for max_pages=${bad_max}'
		}
	}
	// Invalid hysteresis bounds.
	if _ := alloc.new_vmm_atomic_tx_pool(2, 8, 4096, 65536, -1, 2) {
		assert false, 'expected error for min_reserved < 0'
	}
	if _ := alloc.new_vmm_atomic_tx_pool(2, 8, 4096, 65536, 4, 3) {
		assert false, 'expected error for max_reserved < min_reserved'
	}
}

fn test_hier_kv_tsp_policy_edge_cases() {
	// compute_layer_relative_drift: empty and mismatched lengths.
	if _ := codecs.compute_layer_relative_drift([]f32{}, []f32{}) {
		assert false, 'expected error for empty drift vectors'
	}
	if _ := codecs.compute_layer_relative_drift([f32(1.0), 2.0], [f32(1.0)]) {
		assert false, 'expected error for mismatched drift vector lengths'
	}

	// compute_attn_entropy_and_sharpness: empty, negative, zero-sum.
	if _, _ := codecs.compute_attn_entropy_and_sharpness([]f32{}) {
		assert false, 'expected error for empty attn_probs'
	}
	if _, _ := codecs.compute_attn_entropy_and_sharpness([f32(0.5), -0.1, 0.6]) {
		assert false, 'expected error for negative attn_probs entry'
	}
	if _, _ := codecs.compute_attn_entropy_and_sharpness([f32(0.0), 0.0, 0.0]) {
		assert false, 'expected error for zero-sum attn_probs'
	}

	// profile_retrieval_layers_one_pass: empty samples and invalid config.
	if _ := codecs.profile_retrieval_layers_one_pass([]codecs.RetrievalLayerSample{}, codecs.RetrievalProfilerConfig{}) {
		assert false, 'expected error for empty samples'
	}
	sample := [
		codecs.RetrievalLayerSample{
			layer_idx:      0
			exact_out:      [f32(1.0), 0.0]
			compressed_out: [f32(0.9), 0.1]
			attn_probs:     [f32(0.7), 0.3]
		},
	]
	if _ := codecs.profile_retrieval_layers_one_pass(sample, codecs.RetrievalProfilerConfig{
		critical_fraction: 0.0
	}) {
		assert false, 'expected error for critical_fraction=0.0'
	}
	if _ := codecs.profile_retrieval_layers_one_pass(sample, codecs.RetrievalProfilerConfig{
		critical_fraction: 1.5
	}) {
		assert false, 'expected error for critical_fraction > 1.0'
	}
	if _ := codecs.profile_retrieval_layers_one_pass(sample, codecs.RetrievalProfilerConfig{
		full_top_k_blocks: 0
	}) {
		assert false, 'expected error for full_top_k_blocks=0'
	}
	if _ := codecs.profile_retrieval_layers_one_pass(sample, codecs.RetrievalProfilerConfig{
		non_critical_blocks: -1
	}) {
		assert false, 'expected error for non_critical_blocks < 0'
	}
}

fn test_hier_value_index_edge_cases() {
	// Non-positive dimensions.
	if _ := codecs.new_value_block_index(codecs.ValueBlockIndexConfig{
		num_layers: 0
		head_dim:   4
		block_size: 4
		eps:        1e-6
	}) {
		assert false, 'expected error for num_layers=0'
	}
	if _ := codecs.new_value_block_index(codecs.ValueBlockIndexConfig{
		num_layers: 2
		head_dim:   0
		block_size: 4
		eps:        1e-6
	}) {
		assert false, 'expected error for head_dim=0'
	}
	if _ := codecs.new_value_block_index(codecs.ValueBlockIndexConfig{
		num_layers: 2
		head_dim:   4
		block_size: 0
		eps:        1e-6
	}) {
		assert false, 'expected error for block_size=0'
	}
	// Invalid eps (<= 0 or non-finite).
	for bad_eps in [f64(0.0), -1e-6, math.nan(), math.inf(1), math.inf(-1)] {
		if _ := codecs.new_value_block_index(codecs.ValueBlockIndexConfig{
			num_layers: 2
			head_dim:   4
			block_size: 4
			eps:        bad_eps
		}) {
			assert false, 'expected error for eps=${bad_eps}'
		}
	}

	mut idx := codecs.new_value_block_index(codecs.ValueBlockIndexConfig{
		num_layers: 2
		head_dim:   3
		block_size: 4
		eps:        1e-6
	}) or {
		assert false, 'unexpected error constructing valid index: ${err}'
		return
	}

	// Negative token_pos.
	valid_v := [[f32(1.0), 2.0, 3.0], [f32(4.0), 5.0, 6.0]]
	mut got_err := false
	idx.add_token_values(-1, valid_v) or { got_err = true }
	assert got_err, 'expected error for negative token_pos'

	// Layer count mismatch.
	got_err = false
	idx.add_token_values(0, [[f32(1.0), 2.0, 3.0]]) or { got_err = true }
	assert got_err, 'expected error for layer_v length mismatch'

	// Dim length mismatch.
	got_err = false
	idx.add_token_values(0, [[f32(1.0), 2.0, 3.0], [f32(4.0), 5.0]]) or { got_err = true }
	assert got_err, 'expected error for layer head_dim mismatch'

	// Non-finite V value.
	got_err = false
	idx.add_token_values(0, [[f32(1.0), f32(math.nan()), 3.0], [f32(4.0), 5.0, 6.0]]) or {
		got_err = true
	}
	assert got_err, 'expected error for NaN V value'

	// running_stats OOB layer.
	if _, _ := idx.running_stats(-1) {
		assert false, 'expected error for negative layer in running_stats'
	}
	if _, _ := idx.running_stats(2) {
		assert false, 'expected error for OOB layer in running_stats'
	}

	// query_blocks on empty index.
	if _ := idx.query_blocks([valid_v], 1, false) {
		assert false, 'expected error querying empty index'
	}

	idx.add_token_values(0, valid_v) or {
		assert false, 'unexpected error adding valid token values: ${err}'
		return
	}
	if _ := idx.query_blocks([][][]f32{}, 1, false) {
		assert false, 'expected error for empty query_tokens'
	}
	if _ := idx.query_blocks([valid_v], 0, false) {
		assert false, 'expected error for top_k=0'
	}
	if _ := idx.query_blocks([[[f32(1.0), 2.0, 3.0]]], 1, false) {
		assert false, 'expected error for query layer count mismatch'
	}
	if _ := idx.query_blocks([[[f32(1.0), 2.0], [f32(4.0), 5.0, 6.0]]], 1, false) {
		assert false, 'expected error for query dim mismatch'
	}
}

fn test_loop_pass_pool_edge_cases() {
	// Non-positive max_slots and max_passes.
	for bad_slots in [0, -1, -4] {
		if _ := gdn.new_loop_pass_state_pool(bad_slots, 2, 1024, 4) {
			assert false, 'expected error for max_slots=${bad_slots}'
		}
	}
	for bad_passes in [0, -1, -3] {
		if _ := gdn.new_loop_pass_state_pool(2, bad_passes, 1024, 4) {
			assert false, 'expected error for max_passes=${bad_passes}'
		}
	}

	mut pool := gdn.new_loop_pass_state_pool(2, 3, 1024, 4) or {
		assert false, 'unexpected error creating valid pool: ${err}'
		return
	}

	// OOB indices for touch_pass, get_pass, rollback_slot.
	if _ := pool.touch_pass(-1, 0, 1, 42) {
		assert false, 'expected error for negative slot_id in touch_pass'
	}
	if _ := pool.touch_pass(2, 0, 1, 42) {
		assert false, 'expected error for OOB slot_id in touch_pass'
	}
	if _ := pool.touch_pass(0, -1, 1, 42) {
		assert false, 'expected error for negative pass_idx in touch_pass'
	}
	if _ := pool.touch_pass(0, 3, 1, 42) {
		assert false, 'expected error for OOB pass_idx in touch_pass'
	}

	if _ := pool.get_pass(-1, 0) {
		assert false, 'expected error for negative slot_id in get_pass'
	}
	if _ := pool.get_pass(2, 0) {
		assert false, 'expected error for OOB slot_id in get_pass'
	}
	if _ := pool.get_pass(0, -1) {
		assert false, 'expected error for negative pass_idx in get_pass'
	}
	if _ := pool.get_pass(0, 3) {
		assert false, 'expected error for OOB pass_idx in get_pass'
	}

	if _ := pool.rollback_slot(-1, 0) {
		assert false, 'expected error for negative slot_id in rollback_slot'
	}
	if _ := pool.rollback_slot(2, 0) {
		assert false, 'expected error for OOB slot_id in rollback_slot'
	}
	if _ := pool.rollback_slot(0, -1) {
		assert false, 'expected error for negative from_pass_idx in rollback_slot'
	}
	if _ := pool.rollback_slot(0, 3) {
		assert false, 'expected error for OOB from_pass_idx in rollback_slot'
	}

	// Out-of-bounds sentinel -1 on pass_kv_slot and pass_qsa_page_base.
	assert pool.pass_kv_slot(-1, 0) == -1
	assert pool.pass_kv_slot(2, 0) == -1
	assert pool.pass_kv_slot(0, -1) == -1
	assert pool.pass_kv_slot(0, 3) == -1
	assert pool.pass_qsa_page_base(-1, 0) == -1
	assert pool.pass_qsa_page_base(2, 0) == -1
	assert pool.pass_qsa_page_base(0, -1) == -1
	assert pool.pass_qsa_page_base(0, 3) == -1

	// LoopSwaPool invalid constructor and OOB pass_idx.
	if _ := gdn.new_loop_swa_pool(0, 4, 8) {
		assert false, 'expected error for max_passes=0 in new_loop_swa_pool'
	}
	if _ := gdn.new_loop_swa_pool(2, 0, 8) {
		assert false, 'expected error for head_dim=0 in new_loop_swa_pool'
	}
	mut swa := gdn.new_loop_swa_pool(2, 4, 8) or {
		assert false, 'unexpected error creating valid LoopSwaPool: ${err}'
		return
	}
	vec4 := [f32(1.0), 2.0, 3.0, 4.0]
	mut got_err := false
	swa.append_kv(-1, 0, vec4, vec4) or { got_err = true }
	assert got_err, 'expected error for negative pass_idx in append_kv'
	got_err = false
	swa.append_kv(2, 0, vec4, vec4) or { got_err = true }
	assert got_err, 'expected error for OOB pass_idx in append_kv'
	got_err = false
	swa.append_kv(0, 0, [f32(1.0), 2.0], vec4) or { got_err = true }
	assert got_err, 'expected error for key dim mismatch in append_kv'
	if _ := swa.ring_active_entries(0) {
		assert false, 'expected error for pass_idx=0 in ring_active_entries'
	}
	if _ := swa.ring_active_entries(2) {
		assert false, 'expected error for OOB pass_idx in ring_active_entries'
	}
	if _ := swa.kv_entry_count(-1) {
		assert false, 'expected error for negative pass_idx in kv_entry_count'
	}
	if _ := swa.kv_entry_count(2) {
		assert false, 'expected error for OOB pass_idx in kv_entry_count'
	}
}
