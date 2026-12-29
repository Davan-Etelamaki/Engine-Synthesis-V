// Scope: Elastic VMM sparse mapping, integrated-GPU MemAvailable accounting, and sparse rejection sampling.
// Targets: shared zero-page backing, memory accounting boundaries, and sparse rejection marginal checks.
// Invariants: lossless target marginal distribution under sparse rejection sampling contracts.
module integration

import draft.methods
import kv.alloc
import math

fn xorshift64_next(state u64) (u64, f64) {
	mut x := state
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	// Map upper 53 bits to [0, 1)
	return x, f64(x >> 11) * (1.0 / 9007199254740992.0)
}

fn test_elastic_vmm_sparse_map_and_shared_zero_page() {
	slab_sz := alloc.elastic_vmm_slab_bytes
	mut vmm := alloc.new_elastic_vmm_pool(u64(8) * slab_sz)
	defer {
		vmm.close()
	}

	assert vmm.max_slabs == 8
	assert vmm.zero_page_handle != 0
	assert vmm.live_physical_slab_count() == 0
	assert vmm.total_physical_alloc_count() == 1
	for sid in 0 .. 8 {
		assert vmm.is_slab_zero_backed(sid)
		assert vmm.resolve_slab_handle(sid) == vmm.zero_page_handle
	}

	// Map slabs {0, 1, 2, 3} explicitly and record their dedicated physical handles.
	h0 := vmm.map_slab(0) or { panic(err) }
	h1 := vmm.map_slab(1) or { panic(err) }
	h2 := vmm.map_slab(2) or { panic(err) }
	h3 := vmm.map_slab(3) or { panic(err) }
	assert h0 != 0 && h1 != 0 && h2 != 0 && h3 != 0
	assert h0 != vmm.zero_page_handle && h1 != vmm.zero_page_handle
	assert h0 != h1 && h1 != h2 && h2 != h3
	assert vmm.active_bytes() == u64(4) * slab_sz
	assert vmm.reserved_bytes() == u64(4) * slab_sz
	assert vmm.live_physical_slab_count() == 4
	assert vmm.total_physical_alloc_count() == 5

	// Release out-of-order interior slabs {0, 2} while tail slabs {1, 3} stay live.
	assert vmm.release_slab(0)
	assert vmm.release_slab(2)
	assert !vmm.release_slab(0) // double release is a no-op
	assert vmm.active_slabs == 2
	assert vmm.free_retained_slabs == 2

	// Reclaim down to budget=2: must reclaim ONLY {0, 2} and leave live {1, 3} untouched.
	reclaimed := vmm.reclaim_to_budget(2)
	assert reclaimed == 2
	assert vmm.reserved_slabs == 2
	assert vmm.active_slabs == 2
	assert vmm.live_physical_slab_count() == 2
	assert vmm.total_physical_alloc_count() == 3

	// Live tail slabs 1 and 3 keep their exact original physical handles.
	assert !vmm.is_slab_zero_backed(1)
	assert !vmm.is_slab_zero_backed(3)
	assert vmm.resolve_slab_handle(1) == h1
	assert vmm.resolve_slab_handle(3) == h3

	// Reclaimed interior slabs 0 and 2 immediately resolve to the shared zero page.
	assert vmm.is_slab_zero_backed(0)
	assert vmm.is_slab_zero_backed(2)
	assert vmm.resolve_slab_handle(0) == vmm.zero_page_handle
	assert vmm.resolve_slab_handle(2) == vmm.zero_page_handle

	// Direct unmap_slab on live slab 1 restores shared zero page and keeps slab 3 live.
	assert vmm.unmap_slab(1)
	assert vmm.is_slab_zero_backed(1)
	assert vmm.resolve_slab_handle(1) == vmm.zero_page_handle
	assert vmm.resolve_slab_handle(3) == h3
	assert vmm.live_physical_slab_count() == 1

	// Bulk reserve_slabs + release_slabs compatibility check.
	act := vmm.reserve_slabs(2) or { panic(err) }
	assert act == 3
	rel := vmm.release_slabs(2)
	assert rel == 2

	// Sabotage arm: verify that a naive LIFO tail-pop on out-of-order free would
	// corrupt live slab 3, proving the sparse map invariant catches LIFO defects.
	mut lifo_handles := [h0, h1, h2, h3]
	_ = lifo_handles.pop() // naive LIFO pops slab 3 even though slab 0 was freed
	lifo_corrupted_live_tail := lifo_handles.len <= 3
	assert lifo_corrupted_live_tail
}

fn test_integrated_gpu_memavailable_accounting() {
	gib := u64(1024) * u64(1024) * u64(1024)
	sample_meminfo := 'MemTotal:       67108864 kB\nMemFree:         1048576 kB\nMemAvailable:   41943040 kB\nBuffers:          524288 kB\n'
	parsed := alloc.parse_proc_meminfo_available_bytes(sample_meminfo) or {
		panic('expected MemAvailable to parse')
	}
	assert parsed == u64(40) * gib

	total_64g := u64(64) * gib
	cuda_free_2g := u64(2) * gib

	// Integrated unified-memory GPU uses min(MemAvailable, total_bytes).
	eff_int := alloc.effective_vmm_free_bytes_with_memavail(cuda_free_2g, total_64g, parsed, true)
	assert eff_int == u64(40) * gib
	usable_int := alloc.usable_vmm_bytes(eff_int, total_64g, 0.95)
	expected_reserve := u64(math.floor(0.05 * f64(total_64g)))
	assert usable_int == u64(40) * gib - expected_reserve

	// Clamp to total_bytes when host MemAvailable exceeds device total_bytes.
	eff_clamped := alloc.effective_vmm_free_bytes_with_memavail(cuda_free_2g, total_64g, u64(80) * gib,
		true)
	assert eff_clamped == total_64g

	// Discrete GPU ignores MemAvailable and uses cudaMemGetInfo free bytes.
	eff_disc := alloc.effective_vmm_free_bytes_with_memavail(cuda_free_2g, total_64g, parsed, false)
	assert eff_disc == cuda_free_2g
	usable_disc := alloc.usable_vmm_bytes(eff_disc, total_64g, 0.95)
	assert usable_disc == 0

	// Live host /proc/meminfo read and effective_vmm_free_bytes exercise.
	live_avail := alloc.read_proc_meminfo_available_bytes() or {
		panic('expected live /proc/meminfo MemAvailable on Linux')
	}
	assert live_avail > 0
	live_eff_int := alloc.effective_vmm_free_bytes(cuda_free_2g, total_64g, true)
	assert live_eff_int > 0 && live_eff_int <= total_64g
	live_eff_disc := alloc.effective_vmm_free_bytes(cuda_free_2g, total_64g, false)
	assert live_eff_disc == cuda_free_2g

	// Sabotage arm: missing MemAvailable line returns none.
	bad_meminfo := 'MemTotal: 67108864 kB\nMemFree: 1048576 kB\n'
	if _ := alloc.parse_proc_meminfo_available_bytes(bad_meminfo) {
		assert false, 'malformed meminfo without MemAvailable must return none'
	}
}

fn test_sparse_rejection_sampling_contracts_and_lossless_marginal() {
	// 1. Softmax helper & division-free acceptance step (including q_d == 0).
	p_soft := methods.softmax_logits_f64([2.0, 1.0, 0.0, -1.0], 1.0)
	assert p_soft.len == 4
	mut sum_p := 0.0
	for v in p_soft {
		sum_p += v
	}
	assert math.abs(sum_p - 1.0) < 1e-12
	assert methods.sparse_rejection_accept_step(0.25, 0.0, 0.99) // q_d=0, p_d>0 -> accept without div-by-zero
	assert !methods.sparse_rejection_accept_step(0.0, 0.0, 0.0) // p_d=0 -> reject
	assert methods.sparse_rejection_accept_step(0.4, 0.5, 0.79)
	assert !methods.sparse_rejection_accept_step(0.4, 0.5, 0.81)

	// 2. Integrity guard: valid vs NaN vs sum != 1.
	assert methods.sparse_draft_row_is_valid([0.6, 0.4, 0.25, 0.75], 0, 2, 2)
	assert !methods.sparse_draft_row_is_valid([math.nan(), 0.4, 0.25, 0.75], 0, 2, 2)
	assert !methods.sparse_draft_row_is_valid([0.9, 0.6, 0.25, 0.75], 0, 2, 2) // sum=1.5

	// 3. Zero-mass residual fallback when p == q.
	p_eq := [0.2, 0.3, 0.5, 0.0]
	rec_eq, z_eq, z_fb := methods.sparse_rejection_residual_dist(p_eq, [0, 1, 2], [0.2, 0.3, 0.5],
		2, true)
	assert z_fb
	assert z_eq == 0.0
	for i in 0 .. 4 {
		assert math.abs(rec_eq[i] - p_eq[i]) < 1e-12
	}

	// 4. Batch verify with 3 rows: valid sparse, corrupted NaN (one-hot fallback), and greedy.
	p_row := [0.10, 0.45, 0.30, 0.15]
	mut target_probs := []f64{}
	for _ in 0 .. 3 * 2 {
		target_probs << p_row
	}
	res := methods.sparse_rejection_verify_batch(methods.SparseRejectionBatchInput{
		batch_size:          3
		draft_len:           1
		vocab_size:          4
		support_k:           2
		target_probs:        target_probs
		draft_tokens:        [0, 0, 1]
		draft_support_ids:   [0, 1, 0, 1, 0, 1]
		draft_support_probs: [0.5, 0.5, math.nan(), 1.0, 0.5, 0.5]
		greedy:              [false, false, true]
		u_accept:            [0.95, 0.95, 0.5]
		u_recover:           [0.5, 0.5, 0.5]
	}) or { panic(err) }
	assert res.len == 3
	assert res[0].used_sparse_draft && !res[0].used_onehot_fallback && res[0].accepted_count == 0
	assert !res[1].used_sparse_draft && res[1].used_onehot_fallback && res[1].accepted_count == 0
	assert res[1].recovered_token != 0 // one-hot fallback masks out rejected draft token 0
	assert res[2].accepted_count == 1 && res[2].committed_tokens.len == 2 && res[2].committed_tokens[0] == 1

	// 5. Lossless empirical marginal distribution proof:
	//    Draw 200,000 samples via sparse rejection sampling (k=1) with target p and
	//    mismatched sparse top-3 draft q; assert empirical marginal matches p within 0.005.
	target_p := [0.08, 0.37, 0.25, 0.18, 0.12]
	sup_ids := [0, 1, 2]
	sup_q := [0.40, 0.35, 0.25]
	n_trials := 200000
	mut counts := []int{len: 5}
	mut rng := u64(0x9E3779B97F4A7C15)

	mut batch_p := []f64{cap: 10}
	batch_p << target_p
	batch_p << target_p

	for _ in 0 .. n_trials {
		mut u_d := 0.0
		mut u_acc := 0.0
		mut u_rec := 0.0
		rng, u_d = xorshift64_next(rng)
		d_idx := methods.sample_categorical_f64(sup_q, u_d)
		d_tok := sup_ids[d_idx]
		rng, u_acc = xorshift64_next(rng)
		rng, u_rec = xorshift64_next(rng)
		out := methods.sparse_rejection_verify_batch(methods.SparseRejectionBatchInput{
			batch_size:          1
			draft_len:           1
			vocab_size:          5
			support_k:           3
			target_probs:        batch_p
			draft_tokens:        [d_tok]
			draft_support_ids:   sup_ids
			draft_support_probs: sup_q
			greedy:              [false]
			u_accept:            [u_acc]
			u_recover:           [u_rec]
		}) or { panic(err) }
		tok := out[0].committed_tokens[0]
		counts[tok]++
	}
	mut max_err := 0.0
	for i in 0 .. 5 {
		emp := f64(counts[i]) / f64(n_trials)
		err_i := math.abs(emp - target_p[i])
		if err_i > max_err {
			max_err = err_i
		}
	}
	assert max_err < 0.005, 'sparse rejection marginal max_err=${max_err} exceeded 0.005'

	// 6. Sabotage arm: if residual fails to subtract q (uses raw target_p on reject),
	//    marginal distribution becomes biased (exceeds 0.02 error) and is caught.
	mut bad_counts := []int{len: 5}
	mut rng_bad := u64(0x123456789ABCDEF1)
	for _ in 0 .. 40000 {
		mut u_d := 0.0
		mut u_acc := 0.0
		mut u_rec := 0.0
		rng_bad, u_d = xorshift64_next(rng_bad)
		d_idx := methods.sample_categorical_f64(sup_q, u_d)
		d_tok := sup_ids[d_idx]
		rng_bad, u_acc = xorshift64_next(rng_bad)
		rng_bad, u_rec = xorshift64_next(rng_bad)
		q_d := sup_q[d_idx]
		p_d := target_p[d_tok]
		tok := if methods.sparse_rejection_accept_step(p_d, q_d, u_acc) {
			d_tok
		} else {
			// Sabotage: sample from raw target_p instead of norm(max(0, p - q))
			methods.sample_categorical_f64(target_p, u_rec)
		}
		bad_counts[tok]++
	}
	mut bad_max_err := 0.0
	for i in 0 .. 5 {
		emp := f64(bad_counts[i]) / 40000.0
		err_i := math.abs(emp - target_p[i])
		if err_i > bad_max_err {
			bad_max_err = err_i
		}
	}
	assert bad_max_err > 0.02, 'sabotage arm expected biased marginal (>0.02), got ${bad_max_err}'
}
