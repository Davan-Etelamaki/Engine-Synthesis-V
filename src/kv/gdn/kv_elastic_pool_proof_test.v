// KV elastic pool and scheduling proofs: static batch MD key, Cauchy-Schwarz
// lm-head bound, elastic GDN swap pool, ITL yield, conv1d halo split.
module gdn

import math
import os
import storage
import sys

// Proof 21: Static Batch Metadata Reuse Key Invalidation.
// Proves the composite key `(bsz, slot_hash, bt_hash)` hits on steady-state decode
// and immediately invalidates on any single slot swap, page append, or batch resize.
fn test_static_batch_md_reuse_key_invalidation() {
	fnv_mix := fn (h u64, v u64) u64 {
		return (h ^ v) * u64(0x100000001b3)
	}
	compute_md_key := fn [fnv_mix] (slots []int, block_tables [][]int) (int, u64, u64) {
		mut slot_hash := u64(0xcbf29ce484222325)
		for s in slots {
			slot_hash = fnv_mix(slot_hash, u64(s) + u64(1))
		}
		mut bt_hash := u64(0xcbf29ce484222325)
		for bt in block_tables {
			bt_hash = fnv_mix(bt_hash, u64(bt.len) + u64(0x9e3779b97f4a7c15))
			for pid in bt {
				bt_hash = fnv_mix(bt_hash, u64(pid) + u64(1))
			}
		}
		return slots.len, slot_hash, bt_hash
	}

	bsz := 8
	mut slots := []int{len: bsz, init: index * 3 + 1}
	mut block_tables := [][]int{len: bsz}
	for i in 0 .. bsz {
		block_tables[i] = [100 + i * 10, 101 + i * 10, 102 + i * 10]
	}

	cached_bsz, cached_slot_h, cached_bt_h := compute_md_key(slots, block_tables)

	// Steady-state decode: 64 consecutive token steps within existing pages hit 100%.
	for _ in 0 .. 64 {
		k_bsz, k_slot_h, k_bt_h := compute_md_key(slots, block_tables)
		assert k_bsz == cached_bsz
		assert k_slot_h == cached_slot_h
		assert k_bt_h == cached_bt_h
	}

	// Any single slot swap immediately invalidates slot_hash.
	for i in 0 .. bsz {
		mut swapped := slots.clone()
		swapped[i] = 9000 + i
		k_bsz, k_slot_h, k_bt_h := compute_md_key(swapped, block_tables)
		assert k_bsz == cached_bsz
		assert k_slot_h != cached_slot_h
		assert k_bt_h == cached_bt_h
	}

	// Order-preserving swap of two existing slots also invalidates slot_hash.
	mut reordered := slots.clone()
	reordered[0], reordered[1] = reordered[1], reordered[0]
	_, reord_slot_h, _ := compute_md_key(reordered, block_tables)
	assert reord_slot_h != cached_slot_h

	// Any single page append on any slot immediately invalidates bt_hash.
	for i in 0 .. bsz {
		mut bt_copy := [][]int{len: bsz}
		for j in 0 .. bsz {
			bt_copy[j] = block_tables[j].clone()
		}
		bt_copy[i] << (5000 + i)
		k_bsz, k_slot_h, k_bt_h := compute_md_key(slots, bt_copy)
		assert k_bsz == cached_bsz
		assert k_slot_h == cached_slot_h
		assert k_bt_h != cached_bt_h
	}

	// Batch resize invalidates bsz.
	mut smaller_slots := slots[..bsz - 1].clone()
	mut smaller_bt := block_tables[..bsz - 1].clone()
	k_bsz, k_slot_h, k_bt_h := compute_md_key(smaller_slots, smaller_bt)
	assert k_bsz != cached_bsz
	assert k_slot_h != cached_slot_h
	assert k_bt_h != cached_bt_h
}

// Proof 22: Cauchy-Schwarz 2-Byte LM-Head Bound Soundness.
// Proves `|x·w - x_q·w_q| <= ||x_hi||*||w_err|| + ||x_err||*||w||` with directed
// upward rounding never falsely prunes the true argmax across heavy-tailed outlier vectors.
fn test_cauchy_schwarz_2byte_lmhead_bound_soundness() {
	dim := 64
	vocab := 256
	// Deterministic LCG for reproducible heavy-tailed vectors.
	mut rng := u64(0xdeadbeefcafebabe)
	next_f64 := fn [mut rng] () f64 {
		rng = rng * u64(6364136223846793005) + u64(1442695040888963407)
		// Map top 32 bits to [-1.0, 1.0].
		u := f64(rng >> 32) / f64(u64(1) << 32)
		return u * 2.0 - 1.0
	}

	// Simulate 2-byte symmetric quantization (int16-like, 15-bit magnitude).
	quantize_2byte := fn (vec []f64) ([]f64, []f64) {
		mut max_abs := 0.0
		for v in vec {
			a := math.abs(v)
			if a > max_abs {
				max_abs = a
			}
		}
		scale := if max_abs > 0.0 { max_abs / 32767.0 } else { 1.0 }
		mut q := []f64{len: vec.len}
		mut err := []f64{len: vec.len}
		for i, v in vec {
			qi := math.round(v / scale) * scale
			q[i] = qi
			err[i] = v - qi
		}
		return q, err
	}

	l2_norm := fn (vec []f64) f64 {
		mut s := 0.0
		for v in vec {
			s += v * v
		}
		return math.sqrt(s)
	}

	dot := fn (a []f64, b []f64) f64 {
		mut s := 0.0
		for i in 0 .. a.len {
			s += a[i] * b[i]
		}
		return s
	}

	// Build heavy-tailed vocabulary weight matrix W (vocab x dim).
	mut w_mat := [][]f64{len: vocab}
	mut w_q_mat := [][]f64{len: vocab}
	mut w_norm := []f64{len: vocab}
	mut w_err_norm := []f64{len: vocab}
	for v in 0 .. vocab {
		mut w := []f64{len: dim}
		for d in 0 .. dim {
			base := next_f64() * 0.5
			// Inject heavy-tailed outlier spikes on 5% of coordinates.
			outlier := if (v * 13 + d * 7) % 20 == 0 { next_f64() * 40.0 } else { 0.0 }
			w[d] = base + outlier
		}
		wq, werr := quantize_2byte(w)
		w_mat[v] = w
		w_q_mat[v] = wq
		w_norm[v] = l2_norm(w)
		w_err_norm[v] = l2_norm(werr)
	}

	// Conservative directed-rounding upward multiplier for IEEE-754 f64 accumulation.
	round_up := 1.0 + 1e-11
	mut total_pruned := 0

	// Test 16 distinct heavy-tailed query vectors x.
	for q_idx in 0 .. 16 {
		mut x := []f64{len: dim}
		for d in 0 .. dim {
			base := next_f64() * 0.5
			outlier := if (q_idx * 11 + d * 5) % 16 == 0 { next_f64() * 60.0 } else { 0.0 }
			x[d] = base + outlier
		}
		x_hi, x_err := quantize_2byte(x)
		x_hi_norm := l2_norm(x_hi)
		x_err_norm := l2_norm(x_err)

		mut exact_argmax := 0
		mut exact_max := -1e300
		mut lb := []f64{len: vocab}
		mut ub := []f64{len: vocab}
		mut best_lb := -1e300

		for v in 0 .. vocab {
			exact_val := dot(x, w_mat[v])
			q_val := dot(x_hi, w_q_mat[v])
			// Directed-rounded Cauchy-Schwarz bound: ||x_hi||*||w_err|| + ||x_err||*||w||.
			bound := (x_hi_norm * w_err_norm[v] + x_err_norm * w_norm[v]) * round_up + 1e-12

			// Pointwise soundness: true error never exceeds directed-rounded bound.
			assert math.abs(exact_val - q_val) <= bound

			lb[v] = q_val - bound
			ub[v] = q_val + bound
			if lb[v] > best_lb {
				best_lb = lb[v]
			}
			if exact_val > exact_max {
				exact_max = exact_val
				exact_argmax = v
			}
		}

		// True argmax is NEVER pruned (ub[exact_argmax] >= best_lb).
		assert ub[exact_argmax] >= best_lb

		// Verify pruning is non-vacuous across the vocabulary.
		mut pruned := 0
		for v in 0 .. vocab {
			if ub[v] < best_lb {
				pruned++
			}
		}
		assert pruned > vocab / 2
		total_pruned += pruned
	}
	assert total_pruned > 16 * (vocab / 2)
}

struct ElasticGdnProofPool {
	max_slots   int
	state_words int
mut:
	slot_owner     []int
	slot_last_used []int
	slot_state     [][]u64
	job_slot       []int
	host_swap      map[int][]u64
	expected_state [][]u64
	tick           int
	active_res     int
	swap_outs      int
	swap_ins       int
}

fn (mut p ElasticGdnProofPool) ensure_resident(job_id int) int {
	p.tick++
	if p.job_slot[job_id] > 0 {
		s := p.job_slot[job_id]
		assert p.slot_owner[s] == job_id
		p.slot_last_used[s] = p.tick
		return s
	}

	// Find a free slot in 1..max_slots-1.
	mut target := -1
	for s in 1 .. p.max_slots {
		if p.slot_owner[s] == -1 {
			target = s
			break
		}
	}

	// If all 63 active slots are occupied, evict the LRU slot to host RAM.
	if target == -1 {
		mut lru_slot := 1
		mut lru_tick := p.slot_last_used[1]
		for s in 2 .. p.max_slots {
			if p.slot_last_used[s] < lru_tick {
				lru_tick = p.slot_last_used[s]
				lru_slot = s
			}
		}
		victim := p.slot_owner[lru_slot]
		assert victim >= 0
		p.host_swap[victim] = p.slot_state[lru_slot].clone()
		p.job_slot[victim] = -1
		p.slot_owner[lru_slot] = -1
		p.active_res--
		p.swap_outs++
		target = lru_slot
	}

	assert target >= 1 && target < p.max_slots
	// Restore from host RAM if previously swapped out; otherwise initialize state.
	if job_id in p.host_swap {
		restored := p.host_swap[job_id].clone()
		p.host_swap.delete(job_id)
		for w in 0 .. p.state_words {
			assert restored[w] == p.expected_state[job_id][w]
		}
		p.slot_state[target] = restored
		p.swap_ins++
	} else {
		p.slot_state[target] = p.expected_state[job_id].clone()
	}

	p.slot_owner[target] = job_id
	p.slot_last_used[target] = p.tick
	p.job_slot[job_id] = target
	p.active_res++

	// Invariants: permanent null slot 0 untouched, resident count <= 63 (total <= 64).
	assert p.slot_owner[0] == -2
	for w in 0 .. p.state_words {
		assert p.slot_state[0][w] == u64(0)
	}
	assert p.active_res <= p.max_slots - 1
	return target
}

// Proof 23: Elastic GDN 1,024-Job Multiplexing Over <= 64 Resident Slots.
// Proves 1,024 admitted swarm jobs multiplex over <= 64 resident GDN slots with
// permanent null slot 0, LRU host-RAM swap-out/swap-in, 0 slot leaks, and
// bit-exact recurrent state round-trip.
fn test_elastic_gdn_1024_jobs_64_resident_swap_roundtrip() {
	total_jobs := 1024
	max_slots := 64 // slot 0 is permanently reserved as the null slot; slots 1..63 are active
	state_words := 8

	mut pool := ElasticGdnProofPool{
		max_slots:      max_slots
		state_words:    state_words
		slot_owner:     []int{len: max_slots, init: -1}
		slot_last_used: []int{len: max_slots, init: 0}
		slot_state:     [][]u64{len: max_slots, init: []u64{len: state_words, init: u64(0)}}
		job_slot:       []int{len: total_jobs, init: -1}
		host_swap:      map[int][]u64{}
		expected_state: [][]u64{len: total_jobs}
	}
	// Permanently pin slot 0 as the null/sink slot.
	pool.slot_owner[0] = -2

	for j in 0 .. total_jobs {
		mut st := []u64{len: state_words}
		for w in 0 .. state_words {
			// Deterministic non-zero bit pattern per (job, word).
			st[w] = (u64(j + 1) * u64(0x9e3779b97f4a7c15)) ^ (u64(w + 1) * u64(0xbf58476d1ce4e5b9))
		}
		pool.expected_state[j] = st
	}

	// Run 3 interleaved passes over all 1,024 jobs, mutating resident state on every step.
	for pass in 0 .. 3 {
		for idx in 0 .. total_jobs {
			// Stride by 37 (coprime to 1024) to force heavy LRU thrashing across all jobs.
			job_id := (idx * 37 + pass * 13) % total_jobs
			s := pool.ensure_resident(job_id)
			// Verify bit-exact state before step.
			for w in 0 .. state_words {
				assert pool.slot_state[s][w] == pool.expected_state[job_id][w]
			}
			// Advance recurrent state in lockstep with golden reference.
			for w in 0 .. state_words {
				delta := (u64(pass + 1) * u64(0x94d049bb133111eb)) ^ u64(w + 7)
				pool.slot_state[s][w] ^= delta
				pool.expected_state[job_id][w] ^= delta
			}
		}
	}

	// Verify non-vacuous swapping occurred across the 1,024-job swarm.
	assert pool.swap_outs >= total_jobs * 2
	assert pool.swap_ins >= (total_jobs - max_slots) * 2

	// Complete all 1,024 jobs: swap in any swapped-out job to verify final bit-exact state, then release.
	for j in 0 .. total_jobs {
		s := pool.ensure_resident(j)
		for w in 0 .. state_words {
			assert pool.slot_state[s][w] == pool.expected_state[j][w]
		}
		// Release slot.
		pool.slot_owner[s] = -1
		pool.slot_last_used[s] = 0
		for w in 0 .. state_words {
			pool.slot_state[s][w] = u64(0)
		}
		pool.job_slot[j] = -1
		pool.active_res--
	}

	// 0 slot leaks: every active slot 1..63 is free, host_swap is empty, and null slot 0 is intact.
	assert pool.active_res == 0
	assert pool.host_swap.len == 0
	assert pool.slot_owner[0] == -2
	for w in 0 .. state_words {
		assert pool.slot_state[0][w] == u64(0)
	}
	for s in 1 .. max_slots {
		assert pool.slot_owner[s] == -1
	}
}

// Proof 24: Prefill/Decode ITL Yield and Single-Job Chunk Clamp.
// Proves active decode + 10K prefill clamps prefill to 1 job <= shared_chunk_size
// and yields prefill whenever last_step_ms > sloweave_target_itl_ms.
fn test_prefill_decode_itl_yield_and_single_job_clamp() {
	shared_chunk_size := 512
	sloweave_target_itl_ms := 25.0
	active_decode_jobs := 4

	// Two queued prefill jobs: a 10K (10,240-token) job and a 2,048-token job.
	mut prefill_remaining := [10240, 2048]
	// Synthetic step latency trace mixing in-budget (<= 25.0 ms) and over-budget (> 25.0 ms) steps.
	step_latencies := [
		18.5,
		25.0,
		25.01,
		31.2,
		22.0,
		28.4,
		19.8,
		24.99,
		40.0,
		21.5,
	]

	mut yield_steps := 0
	mut prefill_steps := 0
	mut job0_completed_at_step := -1
	mut step := 0

	for prefill_remaining[0] > 0 || prefill_remaining[1] > 0 {
		last_step_ms := step_latencies[step % step_latencies.len]
		step++

		// Decode always runs with full continuity.
		decode_scheduled := active_decode_jobs
		mut prefill_jobs_scheduled := 0
		mut prefill_tokens_scheduled := 0

		if active_decode_jobs > 0 && last_step_ms > sloweave_target_itl_ms {
			// Yield prefill completely when ITL target is exceeded.
			yield_steps++
		} else {
			// Clamp prefill to at most 1 job and <= shared_chunk_size tokens.
			for j in 0 .. prefill_remaining.len {
				if prefill_remaining[j] > 0 {
					chunk := if prefill_remaining[j] < shared_chunk_size {
						prefill_remaining[j]
					} else {
						shared_chunk_size
					}
					prefill_remaining[j] -= chunk
					prefill_jobs_scheduled = 1
					prefill_tokens_scheduled = chunk
					prefill_steps++
					if j == 0 && prefill_remaining[0] == 0 && job0_completed_at_step == -1 {
						job0_completed_at_step = step
					}
					break
				}
			}
		}

		// Per-step invariants.
		assert decode_scheduled == active_decode_jobs
		if last_step_ms > sloweave_target_itl_ms {
			assert prefill_jobs_scheduled == 0
			assert prefill_tokens_scheduled == 0
		} else {
			assert prefill_jobs_scheduled == 1
			assert prefill_tokens_scheduled > 0
			assert prefill_tokens_scheduled <= shared_chunk_size
		}
	}

	assert yield_steps > 0
	assert prefill_steps == (10240 / shared_chunk_size) + (2048 / shared_chunk_size)
	assert job0_completed_at_step > 0
	assert prefill_remaining[0] == 0
	assert prefill_remaining[1] == 0
}

// Proof 25: 2D-Parallel Halo-Split 4-Tap Conv1D+SiLU Bit-Exactness vs Serial.
// Proves 2D-parallel halo-split 4-tap Conv1D+SiLU matches serial 4-tap Conv1D+SiLU
// bit-for-bit across chunk boundaries for seg_len = 64, 128, 256, 300.
fn test_conv1d_halo_split_bit_exact_vs_serial() {
	channels := 16
	chunk_size := 32
	seg_lens := [64, 128, 256, 300]

	silu_f32 := fn (x f32) f32 {
		return f32(f64(x) / (1.0 + math.exp(-f64(x))))
	}

	mut rng := u64(0x123456789abcdef0)
	next_f32 := fn [mut rng] () f32 {
		rng = rng * u64(6364136223846793005) + u64(1442695040888963407)
		u := f64(rng >> 32) / f64(u64(1) << 32)
		return f32(u * 2.0 - 1.0)
	}

	// Shared 4-tap depthwise conv weights, bias, and initial 3-tap history per channel.
	mut w := [][]f32{len: channels}
	mut b := []f32{len: channels}
	mut init_state := [][]f32{len: channels}
	for c in 0 .. channels {
		w[c] = [next_f32(), next_f32(), next_f32(), next_f32()]
		b[c] = next_f32() * f32(0.25)
		init_state[c] = [next_f32(), next_f32(), next_f32()]
	}

	for seg_len in seg_lens {
		mut x := [][]f32{len: seg_len}
		for t in 0 .. seg_len {
			mut row := []f32{len: channels}
			for c in 0 .. channels {
				row[c] = next_f32()
			}
			x[t] = row
		}

		// Serial 4-tap causal Conv1D + SiLU reference.
		mut y_serial := [][]f32{len: seg_len, init: []f32{len: channels}}
		mut serial_state := [][]f32{len: channels}
		for c in 0 .. channels {
			serial_state[c] = init_state[c].clone()
		}
		for t in 0 .. seg_len {
			for c in 0 .. channels {
				mut acc := b[c]
				acc += serial_state[c][0] * w[c][0]
				acc += serial_state[c][1] * w[c][1]
				acc += serial_state[c][2] * w[c][2]
				acc += x[t][c] * w[c][3]
				y_serial[t][c] = silu_f32(acc)
				serial_state[c][0] = serial_state[c][1]
				serial_state[c][1] = serial_state[c][2]
				serial_state[c][2] = x[t][c]
			}
		}

		// 2D-parallel halo-split 4-tap causal Conv1D + SiLU across chunk boundaries.
		mut y_halo := [][]f32{len: seg_len, init: []f32{len: channels}}
		num_chunks := (seg_len + chunk_size - 1) / chunk_size
		assert num_chunks >= 2
		for ck in 0 .. num_chunks {
			t0 := ck * chunk_size
			t1 := if t0 + chunk_size < seg_len { t0 + chunk_size } else { seg_len }
			for c in 0 .. channels {
				// Independent 3-tap left halo for chunk ck.
				mut halo := []f32{len: 3}
				for h in 0 .. 3 {
					src_t := t0 - 3 + h
					halo[h] = if src_t < 0 { init_state[c][3 + src_t] } else { x[src_t][c] }
				}
				for t in t0 .. t1 {
					mut acc := b[c]
					acc += halo[0] * w[c][0]
					acc += halo[1] * w[c][1]
					acc += halo[2] * w[c][2]
					acc += x[t][c] * w[c][3]
					y_halo[t][c] = silu_f32(acc)
					halo[0] = halo[1]
					halo[1] = halo[2]
					halo[2] = x[t][c]
				}
			}
		}

		// Final 3-tap state computed directly from sequence tail.
		mut halo_final_state := [][]f32{len: channels}
		for c in 0 .. channels {
			mut st := []f32{len: 3}
			for h in 0 .. 3 {
				src_t := seg_len - 3 + h
				st[h] = if src_t < 0 { init_state[c][3 + src_t] } else { x[src_t][c] }
			}
			halo_final_state[c] = st
		}

		// Assert bit-for-bit identity for all outputs and final states.
		for t in 0 .. seg_len {
			for c in 0 .. channels {
				assert math.f32_bits(y_halo[t][c]) == math.f32_bits(y_serial[t][c])
			}
		}
		for c in 0 .. channels {
			for h in 0 .. 3 {
				assert math.f32_bits(halo_final_state[c][h]) == math.f32_bits(serial_state[c][h])
			}
		}
	}
}

// Proof: GDN Bounded Resident Pool Production Invariants.
// Exercises production new_gdn_state_manager, enable_bounded_resident_pool(1)
// (single-lane must not deadlock), and enable_bounded_resident_pool(64) +
// alloc_slot_bounded() (permanent null slot 0 never returned, 63 slots allocate,
// 64th returns an error, free_slot(0) is ignored).
fn test_gdn_bounded_resident_pool_production() {
	// Single-lane bounded pool must not deadlock despite reserving null slot 0.
	mut single := new_gdn_state_manager(1, 16, false)
	single.enable_bounded_resident_pool(1)
	s1 := single.alloc_slot_bounded() or {
		panic('single-lane bounded pool deadlocked: ${err}')
	}
	assert s1 >= 0

	// 64-slot bounded pool: slot 0 is permanently reserved; 63 usable slots (1..63).
	mut pool := new_gdn_state_manager(64, 16, false)
	pool.enable_bounded_resident_pool(64)
	mut seen := map[int]bool{}
	for _ in 0 .. 63 {
		sid := pool.alloc_slot_bounded() or { panic(err) }
		assert sid > 0
		assert sid < 64
		assert sid !in seen
		seen[sid] = true
	}
	assert seen.len == 63

	// 64th allocation must fail with an error.
	mut got_err := false
	_ := pool.alloc_slot_bounded() or {
		got_err = true
		-1
	}
	assert got_err

	// free_slot(0) must be ignored: slot 0 stays allocated and pool remains full.
	pool.free_slot(0) or { panic(err) }
	assert pool.slots[0].allocated
	mut still_full := false
	_ := pool.alloc_slot_bounded() or {
		still_full = true
		-1
	}
	assert still_full
}

// Proof: GDN Resident Pool Cap Strictly Bounded by VRAM Slots.
// Calling enable_bounded_resident_pool(vram_slots) with vram_slots = 8 on a
// GdnStateManager created with max_slots = 16 strictly bounds every allocated
// slot to 1 <= sid < 8 (7 usable slots; 8th allocation returns an error and
// never hands out sid >= 8).
fn test_gdn_res_cap_bounded_by_vram_slots() {
	vram_slots := 8
	mut pool := new_gdn_state_manager(16, 16, false)
	pool.enable_bounded_resident_pool(vram_slots)

	mut seen := map[int]bool{}
	for _ in 0 .. (vram_slots - 1) {
		sid := pool.alloc_slot_bounded() or { panic(err) }
		assert sid >= 1
		assert sid < vram_slots
		assert sid !in seen
		seen[sid] = true
	}
	assert seen.len == vram_slots - 1

	// 8th allocation must fail rather than allocating slot >= vram_slots (8..15).
	mut got_err := false
	_ := pool.alloc_slot_bounded() or {
		got_err = true
		-1
	}
	assert got_err

	// Freeing and reallocating stays strictly within 1 <= sid < vram_slots.
	pool.free_slot(3) or { panic(err) }
	reused := pool.alloc_slot_bounded() or { panic(err) }
	assert reused >= 1
	assert reused < vram_slots
	mut full_again := false
	_ := pool.alloc_slot_bounded() or {
		full_again = true
		-1
	}
	assert full_again
}

fn test_gdn_milestone_cache_lazy_slabs_and_pressure_evict() {
	mut mc := new_gdn_milestone_cache(4)
	defer {
		mc.free_slabs()
	}
	// configure_slabs(0, ...) stays disabled with 0 slots.
	mc.configure_slabs(0, 64, 32)
	assert mc.slab_max_slots == 0
	assert mc.slabs.len == 0
	assert mc.alloc_slot(1, 4, [i64(1)], 1) == none

	// configure_slabs(3, 64, 32) allocates metadata only (zero backing pointers).
	mc.configure_slabs(3, 64, 32)
	assert mc.slab_max_slots == 3
	assert mc.slabs.len == 3
	for s in mc.slabs {
		assert s.gdn_ptr == unsafe { nil }
		assert s.ple_ptr == unsafe { nil }
		assert !s.in_use
	}

	// alloc_slot allocates backing lazily for the used slot only.
	s1 := mc.alloc_slot(11, 4, [i64(10)], 1) or { panic('alloc_slot 11 failed') }
	assert s1.gdn_ptr != unsafe { nil }
	assert s1.ple_ptr != unsafe { nil }
	assert mc.slabs[1].gdn_ptr == unsafe { nil }
	assert mc.slabs[2].gdn_ptr == unsafe { nil }

	s2 := mc.alloc_slot(22, 8, [i64(20)], 2) or { panic('alloc_slot 22 failed') }
	assert s2.gdn_ptr != unsafe { nil }
	mc.pin_slot(22)
	assert mc.slabs[2].gdn_ptr == unsafe { nil }

	// M3: evict_unpinned_slabs_for_pressure never frees active in_use checkpoints (11 or 22).
	freed_active, bytes_active, ids_active := mc.evict_unpinned_slabs_for_pressure()
	assert freed_active == 0 && bytes_active == 0 && ids_active.len == 0
	assert mc.slabs[0].gdn_ptr != unsafe { nil } && mc.slabs[0].in_use
	assert mc.slabs[1].gdn_ptr != unsafe { nil } && mc.slabs[1].in_use

	// Once slot 11 is evicted (idle, !in_use), pressure eviction frees its 96 B backing.
	mc.evict_slot(11)
	assert 11 !in mc.slab_id_to_idx
	freed_slots, freed_bytes, evicted_ids := mc.evict_unpinned_slabs_for_pressure()
	assert freed_slots == 1
	assert freed_bytes == u64(96)
	assert evicted_ids.len == 0
	assert mc.slabs[0].gdn_ptr == unsafe { nil }
	assert mc.slabs[0].ple_ptr == unsafe { nil }
	assert 22 in mc.slab_id_to_idx
	assert mc.slabs[1].gdn_ptr != unsafe { nil }
	assert mc.slabs[1].pin_count == 1

	// ensure_slab_backing_status fails closed (-1) on mismatched live buffer size metadata.
	assert ensure_slab_backing_status(mut mc.slabs[1], 128, 32, true) == -1
	assert ensure_slab_backing_status(mut mc.slabs[1], 64, 64, true) == -1
	assert mc.slabs[1].gdn_bytes == 64 && mc.slabs[1].ple_bytes == 32

	// M2: evict_slot refuses clearing a pinned slab (pin_count == 1 stays intact).
	mc.evict_slot(22)
	assert 22 in mc.slab_id_to_idx && mc.slabs[1].pin_count == 1 && mc.slabs[1].in_use
	freed2, bytes2, ids2 := mc.evict_unpinned_slabs_for_pressure()
	assert freed2 == 0 && bytes2 == 0 && ids2.len == 0

	// Unpinning, evicting, and reclaiming frees remaining slot 22 backing.
	mc.unpin_slot(22)
	mc.evict_slot(22)
	freed3, bytes3, ids3 := mc.evict_unpinned_slabs_for_pressure()
	assert freed3 == 1 && bytes3 == u64(96) && ids3.len == 0
	assert mc.slab_id_to_idx.len == 0
}

fn test_gdn_milestone_two_in_use_slabs_denied_ram_guard_preserved() {
	mut mc := new_gdn_milestone_cache(4)
	mc.configure_slabs(3, 64, 32)
	defer {
		mc.slab_gdn_bytes = 64
		mc.free_slabs()
	}
	s1 := mc.alloc_slot(1, 4, [i64(1)], 1) or { panic('alloc_slot 1 failed') }
	s2 := mc.alloc_slot(2, 4, [i64(2)], 1) or { panic('alloc_slot 2 failed') }
	p1_gdn := s1.gdn_ptr
	p1_ple := s1.ple_ptr
	p2_gdn := s2.gdn_ptr
	p2_ple := s2.ple_ptr
	// Force host RAM guard denial for the 3rd slot without modifying live slabs.
	mc.slab_gdn_bytes = u64(1) << 50
	assert mc.alloc_slot(3, 4, [i64(3)], 1) == none
	assert mc.slabs[0].in_use && mc.slabs[0].gdn_ptr == p1_gdn && mc.slabs[0].ple_ptr == p1_ple
	assert mc.slabs[1].in_use && mc.slabs[1].gdn_ptr == p2_gdn && mc.slabs[1].ple_ptr == p2_ple
	assert mc.drain_evicted_ckpts().len == 0
}

fn test_gdn_milestone_pressure_evict_idle_retains_and_drains_ids() {
	mut mc := new_gdn_milestone_cache(4)
	mc.configure_slabs(2, 64, 32)
	defer {
		mc.free_slabs()
	}
	_ = mc.alloc_slot(31, 4, [i64(31)], 1) or { panic('alloc_slot 31 failed') }
	_ = mc.alloc_slot(42, 4, [i64(42)], 1) or { panic('alloc_slot 42 failed') }
	mc.pin_slot(42)
	// Mark slot 31 idle (!in_use) while retaining id=31 and heap backing.
	mc.slabs[0].in_use = false
	freed, bytes, evicted_ids := mc.evict_unpinned_slabs_for_pressure()
	assert freed == 1 && bytes == u64(96) && evicted_ids == [31]
	assert mc.slabs[0].gdn_ptr == unsafe { nil } && mc.slabs[0].ple_ptr == unsafe { nil }
	assert mc.slabs[0].id == -1 && 31 !in mc.slab_id_to_idx
	assert mc.drain_evicted_ckpts() == [31]
	assert mc.drain_evicted_ckpts().len == 0
	assert mc.slabs[1].in_use && mc.slabs[1].gdn_ptr != unsafe { nil }
	mc.unpin_slot(42)
}

fn test_loop_swa_pool_pass1_in_place_ring_steady_state() {
	mut pool := new_loop_swa_pool(2, 4, 4) or { panic(err) }
	pool.pass1_cap_tokens = 8
	for t := 0; t < 8; t++ {
		pool.append_kv(0, t, [f32(t), 1.0, 2.0, 3.0], [f32(-t), 0.5, 1.5, 2.5]) or { panic(err) }
	}
	assert pool.pass1_count == 8 && pool.pass1_global_keys.len == 8
	k0_ptr := voidptr(pool.pass1_global_keys[0].data)
	v0_ptr := voidptr(pool.pass1_global_values[0].data)
	for t := 8; t < 200; t++ {
		pool.append_kv(0, t, [f32(t), 1.0, 2.0, 3.0], [f32(-t), 0.5, 1.5, 2.5]) or { panic(err) }
	}
	assert pool.pass1_count == 8 && pool.pass1_global_keys.len == 8
	assert pool.pass1_head == 200 % 8
	// Confirm in-place reuse (zero per-token slice reallocation on full ring).
	assert voidptr(pool.pass1_global_keys[0].data) == k0_ptr
	assert voidptr(pool.pass1_global_values[0].data) == v0_ptr
	mut seen := map[int]bool{}
	for i := 0; i < 8; i++ {
		pos := pool.pass1_global_positions[i]
		assert pos >= 192 && pos <= 199 && !seen[pos]
		seen[pos] = true
		assert pool.pass1_global_keys[i][0] == f32(pos)
		assert pool.pass1_global_values[i][0] == f32(-pos)
	}
	// Populate Pass-2 SWA ring as well, then reset() and verify full reclamation + clean reuse.
	pool.append_kv(1, 50, [f32(5.0), 6.0, 7.0, 8.0], [f32(1.0), 2.0, 3.0, 4.0]) or { panic(err) }
	assert (pool.kv_entry_count(1) or { panic(err) }) == 1
	pool.reset()
	assert pool.pass1_head == 0 && pool.pass1_count == 0
	assert pool.pass1_global_keys.len == 0 && pool.pass1_global_keys.cap == 0
	assert pool.pass1_global_values.len == 0 && pool.pass1_global_values.cap == 0
	assert pool.pass1_global_positions.len == 0 && pool.pass1_global_positions.cap == 0
	assert (pool.kv_entry_count(0) or { panic(err) }) == 0
	assert (pool.kv_entry_count(1) or { panic(err) }) == 0
	assert pool.extra_pass_rings[0].write_cursor == 0 && pool.extra_pass_rings[0].total_writes == 0
	pool.append_kv(0, 7, [f32(7.0), 1.0, 2.0, 3.0], [f32(-7.0), 0.5, 1.5, 2.5]) or { panic(err) }
	assert pool.pass1_count == 1 && pool.pass1_global_positions == [7]
}

fn test_gdn_milestone_slab_mmap_backing_and_reset() {
	big_bytes := u64(2) * 1024 * 1024
	small_bytes := u64(4096)
	mut mc := new_gdn_milestone_cache(2)
	mc.configure_slabs(2, big_bytes, small_bytes)
	mut s0 := mc.slabs[0]
	assert ensure_slab_backing_status(mut s0, big_bytes, small_bytes, true) == 0
	assert s0.gdn_ptr != unsafe { nil } && s0.gdn_is_mmap
	assert s0.ple_ptr != unsafe { nil } && !s0.ple_is_mmap
	// Anonymous mmap is zero-initialized on first touch; write sentinel and verify readback.
	unsafe {
		gp := &u8(s0.gdn_ptr)
		pp := &u8(s0.ple_ptr)
		assert gp[0] == 0 && gp[int(big_bytes - 1)] == 0
		assert pp[0] == 0 && pp[int(small_bytes - 1)] == 0
		gp[0] = 0x42
		gp[int(big_bytes - 1)] = 0x7e
		pp[0] = 0xa5
		assert gp[0] == 0x42 && gp[int(big_bytes - 1)] == 0x7e && pp[0] == 0xa5
	}
	s0.id = 11
	s0.in_use = false
	s0.pin_count = 0
	freed_slots, freed_bytes, evicted_ids := mc.evict_unpinned_slabs_for_pressure()
	assert freed_slots == 1 && freed_bytes == big_bytes + small_bytes && evicted_ids == [11]
	assert s0.gdn_ptr == unsafe { nil } && !s0.gdn_is_mmap
	assert s0.ple_ptr == unsafe { nil } && !s0.ple_is_mmap
	// Re-allocate cleanly after munmap/free and release via free_slabs().
	assert ensure_slab_backing_status(mut s0, big_bytes, small_bytes, true) == 0
	assert s0.gdn_ptr != unsafe { nil } && s0.gdn_is_mmap
	unsafe {
		assert (&u8(s0.gdn_ptr))[0] == 0
	}
	mc.free_slabs()
	assert mc.slabs.len == 0

	// Exact 1 MiB vs (1 MiB - 1) boundary + reclaim_one_idle_slab_backing coverage.
	exact_1m := gdn_slab_mmap_threshold_bytes
	below_1m := gdn_slab_mmap_threshold_bytes - 1
	mut mc_b := new_gdn_milestone_cache(3)
	mc_b.configure_slabs(3, exact_1m, below_1m)
	mut b0 := mc_b.slabs[0]
	mut b1 := mc_b.slabs[1]
	mut b2 := mc_b.slabs[2]
	assert ensure_slab_backing_status(mut b0, exact_1m, below_1m, true) == 0
	assert b0.gdn_is_mmap && !b0.ple_is_mmap
	assert ensure_slab_backing_status(mut b1, exact_1m, below_1m, true) == 0
	assert ensure_slab_backing_status(mut b2, exact_1m, below_1m, true) == 0
	b0.id = 21
	b0.in_use = true
	b0.access_tick = 1
	b1.id = 22
	b1.in_use = false
	b1.pin_count = 1
	b1.access_tick = 2
	b2.id = 23
	b2.in_use = false
	b2.pin_count = 0
	b2.access_tick = 10
	mc_b.slab_id_to_idx[21] = 0
	mc_b.slab_id_to_idx[22] = 1
	mc_b.slab_id_to_idx[23] = 2
	assert mc_b.reclaim_one_idle_slab_backing(-1)
	assert b0.gdn_ptr != unsafe { nil } && b0.in_use
	assert b1.gdn_ptr != unsafe { nil } && b1.pin_count == 1
	assert b2.gdn_ptr == unsafe { nil } && !b2.gdn_is_mmap
	assert b2.ple_ptr == unsafe { nil } && !b2.ple_is_mmap
	assert 23 !in mc_b.slab_id_to_idx && 23 in mc_b.last_evicted_ckpts
	assert !mc_b.reclaim_one_idle_slab_backing(-1)
	mc_b.free_slabs()
}

fn read_proc_rss_anon_kib() i64 {
	txt := os.read_file('/proc/self/status') or { panic('read /proc/self/status failed: ${err}') }
	for line in txt.split_into_lines() {
		if line.starts_with('RssAnon:') {
			parts := line.all_after('RssAnon:').trim_space().split(' ')
			if parts.len > 0 {
				return parts[0].i64()
			}
		}
	}
	panic('RssAnon not found in /proc/self/status')
}

fn test_gdn_milestone_mmap_evict_rss_drop_and_bounds() {
	slab_bytes := u64(4) * 1024 * 1024
	ple_bytes := u64(2) * 1024 * 1024
	mut mc := new_gdn_milestone_cache(16)
	mc.configure_slabs(10, slab_bytes, ple_bytes)
	defer {
		mc.free_slabs()
	}
	rss_base := read_proc_rss_anon_kib()
	// Allocate and touch 8 x (4 MiB gdn + 2 MiB ple) = 48 MiB anonymous mmap slabs.
	for id := 1; id <= 8; id++ {
		mut s := mc.alloc_slot(id, id * 4, [i64(id)], 1) or { panic('alloc_slot ${id} failed') }
		assert s.gdn_ptr != unsafe { nil } && s.gdn_is_mmap
		assert s.ple_ptr != unsafe { nil } && s.ple_is_mmap
		unsafe {
			gp := &u8(s.gdn_ptr)
			for off := u64(0); off < slab_bytes; off += 4096 {
				gp[int(off)] = u8((id + int(off >> 12)) & 0xff)
			}
			pp := &u8(s.ple_ptr)
			for off := u64(0); off < ple_bytes; off += 4096 {
				pp[int(off)] = u8((id * 3 + int(off >> 12)) & 0xff)
			}
		}
		mc.disk_ckpts[id] = true
		mc.disk_ckpt_hashes[id] = u64(0xabc000 + id)
	}
	rss_peak := read_proc_rss_anon_kib()
	assert rss_peak - rss_base >= 40 * 1024, 'expected >=40 MiB RssAnon faulted in, got ${rss_peak - rss_base} KiB'
	// Evict all 8 unpinned slabs: warm floor keeps 4 virtual mappings (MADV_DONTNEED) and unmaps 4.
	for id := 1; id <= 8; id++ {
		mc.evict_slot(id)
	}
	rss_after := read_proc_rss_anon_kib()
	mut gdn_backed := 0
	mut gdn_unmapped := 0
	mut ple_backed := 0
	mut ple_unmapped := 0
	for s in mc.slabs {
		if s.gdn_ptr != unsafe { nil } {
			gdn_backed++
		} else if !s.gdn_is_mmap {
			gdn_unmapped++
		}
		if s.ple_ptr != unsafe { nil } {
			ple_backed++
		} else if !s.ple_is_mmap {
			ple_unmapped++
		}
	}
	assert gdn_backed == 4 && gdn_unmapped == 6
	assert ple_backed == 4 && ple_unmapped == 6
	assert mc.slab_id_to_idx.len == 0
	assert mc.disk_ckpts.len == 0
	assert mc.disk_ckpt_hashes.len == 0
	assert rss_peak - rss_after >= 36 * 1024, 'expected >=36 MiB RssAnon drop after evict, got ${rss_peak - rss_after} KiB'

	// madvise(MADV_DONTNEED) failure on mlocked anonymous mmap must fall back to munmap.
	mut mc_madv := new_gdn_milestone_cache(2)
	mc_madv.configure_slabs(2, u64(4096), u64(0))
	madv_p := sys.mmap(unsafe { nil }, u64(4096), sys.prot_read | sys.prot_write,
		sys.map_private | sys.map_anonymous, -1, 0)
	assert madv_p != unsafe { nil } && madv_p != sys.map_failed
	if sys.mlock(madv_p, u64(4096)) == 0 {
		mc_madv.slabs[0].gdn_ptr = madv_p
		mc_madv.slabs[0].gdn_is_mmap = true
		mc_madv.release_evicted_slab_backing(mut mc_madv.slabs[0], 0)
		assert mc_madv.slabs[0].gdn_ptr == unsafe { nil } && !mc_madv.slabs[0].gdn_is_mmap
	} else {
		eprintln('[test] INFO: sys.mlock unavailable (errno=${sys.last_errno()}); skipping madvise-failure fallback assertion')
		if sys.munmap(madv_p, u64(4096)) != 0 {
			eprintln('[test] WARN: munmap failed in mlock skip path (errno=${sys.last_errno()})')
		}
	}
	mc_madv.free_slabs()

	// Real attached DiskTier: spill/evict/reclaim/free_slabs keep disk_ckpts consistent.
	tmp_dir := os.join_path(os.temp_dir(), 'es_gdn_p0f_disk_${os.getpid()}')
	if os.exists(tmp_dir) {
		os.rmdir_all(tmp_dir) or { panic(err) }
	}
	os.mkdir_all(tmp_dir) or { panic(err) }
	mut dt := storage.new_disk_tier(tmp_dir, 64)
	defer {
		dt.close_all()
		os.rmdir_all(tmp_dir) or {}
	}
	mut mc_d := new_gdn_milestone_cache(4)
	mc_d.configure_slabs(2, 64, 32)
	mc_d.attach_disk_tier(&dt)
	mut d1 := mc_d.alloc_slot(101, 4, [i64(1)], 1) or { panic('alloc 101 failed') }
	d1.chained_hash = u64(0x1111)
	mut d2 := mc_d.alloc_slot(102, 4, [i64(2)], 1) or { panic('alloc 102 failed') }
	d2.chained_hash = u64(0x2222)
	mc_d.spill_slab_to_disk(d1) or { panic(err) }
	mc_d.spill_slab_to_disk(d2) or { panic(err) }
	assert 101 in mc_d.disk_ckpts && 102 in mc_d.disk_ckpts
	mc_d.slabs[0].in_use = false
	mc_d.slabs[1].in_use = false
	assert mc_d.reclaim_one_idle_slab_backing(-1)
	freed_n, _, _ := mc_d.evict_unpinned_slabs_for_pressure()
	assert freed_n == 1
	assert mc_d.disk_ckpts.len == 0 && mc_d.disk_ckpt_hashes.len == 0
	assert !dt.has_page(gdn_ckpt_disk_key(101)) && !dt.has_page(gdn_hash_disk_key(u64(0x1111)))
	assert !dt.has_page(gdn_ckpt_disk_key(102)) && !dt.has_page(gdn_hash_disk_key(u64(0x2222)))
	// Prune stale disk_ckpts entries on spill/evict when DiskTier loses pages underneath.
	mut d3 := mc_d.alloc_slot(201, 4, [i64(3)], 1) or { panic('alloc 201 failed') }
	d3.chained_hash = u64(0x3333)
	mc_d.spill_slab_to_disk(d3) or { panic(err) }
	for sid := 300; sid < 400; sid++ {
		mc_d.disk_ckpts[sid] = true
		mc_d.disk_ckpt_hashes[sid] = u64(sid)
	}
	_ = mc_d.alloc_slot(202, 4, [i64(4)], 1) or { panic('alloc 202 failed') }
	_ = mc_d.alloc_slot(203, 4, [i64(5)], 1) or { panic('alloc 203 failed') }
	assert mc_d.disk_ckpts.len <= 4 && mc_d.disk_ckpt_hashes.len <= 4
	mc_d.free_slabs()
	assert mc_d.disk_ckpts.len == 0 && mc_d.disk_ckpt_hashes.len == 0

	// Burst alloc/evict without disk tier drops stale disk_ckpts and caps last_evicted_ckpts FIFO exactly.
	mc.configure_slabs(2, 64, 32)
	_ = mc.drain_evicted_ckpts()
	for id := 1; id <= gdn_max_evicted_ckpts_queue + 500; id++ {
		mc.disk_ckpts[id] = true
		mc.disk_ckpt_hashes[id] = u64(id)
		assert mc.alloc_slot(id, 4, [i64(id)], 1) != none
	}
	assert mc.last_evicted_ckpts.len == gdn_max_evicted_ckpts_queue
	assert mc.last_evicted_ckpts[0] == 499
	assert mc.last_evicted_ckpts[gdn_max_evicted_ckpts_queue - 1] == 4594
	assert mc.disk_ckpts.len <= 2 && mc.disk_ckpt_hashes.len <= 2
	last_id := gdn_max_evicted_ckpts_queue + 500
	mc.evict_slot(last_id)
	mc.evict_slot(last_id - 1)
	assert mc.disk_ckpts.len == 0 && mc.disk_ckpt_hashes.len == 0
}
