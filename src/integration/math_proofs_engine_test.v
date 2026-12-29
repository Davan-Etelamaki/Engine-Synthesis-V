// Scope: Engine-wide conservation laws and optimality invariants across KV, drafting, grammar, and tokenization.
// Targets: PageTable/Radix conservation, slot inequalities, rejection sampling, ReplaySAM, JSON FSM, and Viterbi.
// Invariants: cached page count matches alive non-root nodes and randomized boundary checks hold exactly.
module integration

import cognition.dfa
import cognition.grammar
import draft.replay
import kv.core as kv_core
import math
import scheduler.core as sched_core
import scheduler.infra
import scheduler.policy
import strings
import tokenizer

// Deterministic xorshift64* PRNG for reproducible mathematical torture tests.
struct MathRng {
mut:
	state u64
}

fn new_math_rng(seed u64) MathRng {
	return MathRng{
		state: if seed != 0 { seed } else { u64(0x9e3779b97f4a7c15) }
	}
}

@[inline]
fn (mut r MathRng) next_u64() u64 {
	mut x := r.state
	x ^= x >> 12
	x ^= x << 25
	x ^= x >> 27
	r.state = x
	return x * u64(0x2545F4914F6CDD1D)
}

@[inline]
fn (mut r MathRng) next_int(bound int) int {
	if bound <= 1 {
		return 0
	}
	return int(r.next_u64() % u64(bound))
}

@[inline]
fn (mut r MathRng) next_f64() f64 {
	// 53-bit uniform in [0, 1)
	return f64(r.next_u64() >> 11) * (1.0 / 9007199254740992.0)
}

// ============================================================================
// 1. KV PageTable & RadixTree Conservation Laws (1,000-op PRNG torture)
// ============================================================================

fn assert_kv_conservation_invariants(pt &kv_core.PageTable, rt &kv_core.RadixTree, total_pages int, step int) {
	assert pt.pages.len == total_pages, 'step ${step}: pages.len=${pt.pages.len} != ${total_pages}'

	// Check free_list has no duplicates, valid indices, and every free_list entry is actually free_page with ref_count == 0.
	mut in_free := []bool{len: total_pages, init: false}
	for pid in pt.free_list {
		assert pid >= 0 && pid < total_pages, 'step ${step}: free_list out-of-range pid=${pid}'
		assert !in_free[pid], 'step ${step}: duplicate pid=${pid} in free_list'
		in_free[pid] = true
		assert pt.pages[pid].state == .free_page, 'step ${step}: free_list pid=${pid} has state=${pt.pages[pid].state}'
		assert pt.pages[pid].ref_count == 0, 'step ${step}: free_list pid=${pid} has ref_count=${pt.pages[pid].ref_count}'
	}

	mut unique_allocated := 0
	for pid, p in pt.pages {
		assert (p.state == .free_page && p.ref_count == 0)
			|| (p.state != .free_page && p.ref_count >= 1), 'step ${step}: invalid state=${p.state} ref_count=${p.ref_count} on pid=${pid}'
		if p.state == .free_page {
			assert in_free[pid], 'step ${step}: free_page pid=${pid} missing from free_list'
			assert p.ref_count == 0, 'step ${step}: free_page pid=${pid} has ref_count=${p.ref_count}'
		} else {
			assert !in_free[pid], 'step ${step}: allocated pid=${pid} also present in free_list'
			assert p.ref_count >= 1, 'step ${step}: allocated pid=${pid} has ref_count=${p.ref_count}'
			unique_allocated++
		}
	}

	assert pt.free_list.len + unique_allocated == total_pages, 'step ${step}: conservation violated: free(${pt.free_list.len}) + alloc(${unique_allocated}) != ${total_pages}'

	// Verify RadixTree cached_pages matches alive non-root node count.
	mut alive_radix := 0
	for i := 1; i < rt.nodes.len; i++ {
		if rt.nodes[i].alive {
			alive_radix++
			pid := rt.nodes[i].page_id
			assert pid >= 0 && pid < total_pages, 'step ${step}: radix node ${i} invalid pid=${pid}'
			assert pt.pages[pid].state != .free_page, 'step ${step}: radix node ${i} points to freed pid=${pid}'
			assert pt.pages[pid].ref_count >= 1, 'step ${step}: radix node ${i} pid=${pid} ref_count=0'
		}
	}
	assert rt.cached_pages() == alive_radix, 'step ${step}: radix cached_pages=${rt.cached_pages()} != alive=${alive_radix}'
}

fn test_math_kv_pagetable_and_radix_conservation_laws() {
	total_pages := 64
	page_size := 4
	mut pt := kv_core.new_page_table(total_pages, page_size, true, false)
	mut rt := kv_core.new_radix_tree()
	mut rng := new_math_rng(0xC0FFEE_2026_0001)

	mut active_seqs := []int{}
	mut seq_tokens := map[int][]u32{}
	mut active_snaps := []int{}
	mut next_seq_id := 1

	assert_kv_conservation_invariants(&pt, &rt, total_pages, 0)

	// 1,000-op deterministic PRNG torture of alloc/extend/share(CoW)/free/evict/prefix-insert/prefix-match
	for step := 1; step <= 1000; step++ {
		op := rng.next_int(100)
		if op < 28 {
			// Allocate new sequence or extend an existing sequence
			if active_seqs.len == 0 || rng.next_int(2) == 0 {
				sid := next_seq_id
				next_seq_id++
				n_toks := 1 + rng.next_int(12)
				mut toks := []u32{len: n_toks}
				for i := 0; i < n_toks; i++ {
					toks[i] = u32(1 + rng.next_int(6))
				}
				if _ := pt.append_tokens_kv(sid, toks) {
					active_seqs << sid
					seq_tokens[sid] = toks
				}
			} else {
				idx := rng.next_int(active_seqs.len)
				sid := active_seqs[idx]
				n_toks := 1 + rng.next_int(8)
				mut toks := []u32{len: n_toks}
				for i := 0; i < n_toks; i++ {
					toks[i] = u32(1 + rng.next_int(6))
				}
				if _ := pt.append_tokens_kv(sid, toks) {
					mut cur := seq_tokens[sid] or { []u32{} }
					cur << toks
					seq_tokens[sid] = cur
				}
			}
		} else if op < 44 {
			// Share via CoW snapshot + fork_sequence
			if active_seqs.len > 0 {
				sid := active_seqs[rng.next_int(active_seqs.len)]
				pids := pt.seq_pages[sid] or { []int{} }
				slen := pt.seq_lens[sid] or { 0 }
				if pids.len > 0 {
					snap_id := pt.create_snapshot(pids, slen, 0)
					active_snaps << snap_id
					if rng.next_int(2) == 0 {
						new_sid := next_seq_id
						next_seq_id++
						if _ := pt.fork_sequence(snap_id, new_sid) {
							active_seqs << new_sid
							seq_tokens[new_sid] = (seq_tokens[sid] or { []u32{} }).clone()
						}
					}
				}
			}
		} else if op < 58 {
			// Insert full-page prefix of an active sequence into RadixTree (pinning newly cached pages)
			if active_seqs.len > 0 {
				sid := active_seqs[rng.next_int(active_seqs.len)]
				toks := seq_tokens[sid] or { []u32{} }
				pids := pt.seq_pages[sid] or { []int{} }
				if toks.len >= page_size && pids.len > 0 {
					_, inserted_pids := rt.insert_prefix_with_state_tracked(toks, pids, page_size, -1, 0)
					if inserted_pids.len > 0 {
						pt.pin_pages(inserted_pids)
					}
				}
			}
		} else if op < 72 {
			// Prefix match + attach_prefix_pages (shared prefix reuse)
			n_toks := page_size + rng.next_int(12)
			mut q := []u32{len: n_toks}
			for i := 0; i < n_toks; i++ {
				q[i] = u32(1 + rng.next_int(6))
			}
			matched_len, matched_pids := rt.match_prefix(q, page_size)
			assert matched_len >= 0 && matched_len <= q.len
			assert matched_len == matched_pids.len * page_size
			if matched_pids.len > 0 && rng.next_int(2) == 0 {
				new_sid := next_seq_id
				next_seq_id++
				pt.attach_prefix_pages(new_sid, matched_pids, matched_len) or {
					panic('step ${step}: attach_prefix_pages failed: ${err}')
				}
				active_seqs << new_sid
				seq_tokens[new_sid] = q[..matched_len].clone()
			}
		} else if op < 84 {
			// Free a random active sequence
			if active_seqs.len > 0 {
				idx := rng.next_int(active_seqs.len)
				sid := active_seqs[idx]
				pt.free_sequence(sid)
				active_seqs.delete(idx)
				seq_tokens.delete(sid)
			}
		} else if op < 92 {
			// Release a random snapshot
			if active_snaps.len > 0 {
				idx := rng.next_int(active_snaps.len)
				snap_id := active_snaps[idx]
				pt.release_snapshot(snap_id)
				active_snaps.delete(idx)
			}
		} else {
			// Evict LRU pages from RadixTree and release their radix pin in PageTable
			want := 1 + rng.next_int(4)
			evicted, _ := rt.evict_lru_with_checkpoints(want)
			for pid in evicted {
				pt.free_page(pid)
			}
		}

		assert_kv_conservation_invariants(&pt, &rt, total_pages, step)
	}

	// Full release: zero leaks proof!
	for sid in active_seqs {
		pt.free_sequence(sid)
	}
	active_seqs.clear()
	for snap_id in active_snaps {
		pt.release_snapshot(snap_id)
	}
	active_snaps.clear()
	evicted_all, _ := rt.evict_lru_with_checkpoints(total_pages * 2)
	for pid in evicted_all {
		pt.free_page(pid)
	}

	assert_kv_conservation_invariants(&pt, &rt, total_pages, 1001)
	assert pt.free_list.len == total_pages, 'leak detected after full release: free=${pt.free_list.len} != ${total_pages}'
	assert rt.cached_pages() == 0, 'radix leak after full evict: cached_pages=${rt.cached_pages()}'

	// Prefix monotonicity L(p + s) >= L(p) and upper bound L(p) <= |p|
	mut pt2 := kv_core.new_page_table(64, page_size, false, false)
	mut rt2 := kv_core.new_radix_tree()
	// Insert 12 distinct multi-block prefixes with shared stems
	for k := 0; k < 12; k++ {
		mut ptoks := []u32{cap: 16}
		for i := 0; i < 16; i++ {
			// Shared first block for groups of 3, diverging later
			val := if i < 4 {
				u32(1 + (k / 3))
			} else if i < 8 {
				u32(10 + (k % 3))
			} else {
				u32(20 + k + i)
			}
			ptoks << val
		}
		pids := pt2.append_tokens_kv(k + 1, ptoks) or { panic(err) }
		_, ins := rt2.insert_prefix_with_state_tracked(ptoks, pids, page_size, -1, 0)
		pt2.pin_pages(ins)
	}

	// Test 100 random (p, s) pairs (including sub-block, exact-block, and multi-block lengths)
	for trial := 0; trial < 100; trial++ {
		p_len := rng.next_int(17) // 0..16
		s_len := 1 + rng.next_int(12)
		mut p := []u32{len: p_len}
		for i := 0; i < p_len; i++ {
			if trial % 2 == 0 {
				// Draw from stem alphabet so matches actually occur frequently
				p[i] = if i < 4 {
					u32(1 + rng.next_int(4))
				} else if i < 8 {
					u32(10 + rng.next_int(3))
				} else {
					u32(20 + rng.next_int(28))
				}
			} else {
				p[i] = u32(1 + rng.next_int(8))
			}
		}
		mut ps := p.clone()
		for i := 0; i < s_len; i++ {
			ps << u32(1 + rng.next_int(30))
		}
		lp, _ := rt2.match_prefix(p, page_size)
		lps, _ := rt2.match_prefix(ps, page_size)
		assert lp >= 0 && lp <= p.len, 'trial ${trial}: L(p)=${lp} out of [0, ${p.len}]'
		assert lps >= 0 && lps <= ps.len, 'trial ${trial}: L(p+s)=${lps} out of [0, ${ps.len}]'
		assert lp % page_size == 0 && lps % page_size == 0
		assert lps >= lp, 'trial ${trial}: prefix monotonicity violated: L(p+s)=${lps} < L(p)=${lp}'
	}
}

// ============================================================================
// 2. Dynamic Context & Slot Budget Inequalities
// ============================================================================

fn test_math_context_budget_and_slot_inequalities() {
	page_size := 256
	model_max := 393216

	// 2A. Exact 6 @ 393k vs 200+ @ 10k bounds
	b_393k := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:     389120
		max_tokens:        4096
		page_size:         page_size
		model_max_seq_len: model_max
	})
	assert !b_393k.exceeds_model_limit
	assert b_393k.max_context_tokens == 393216
	// ceil(393216 / 256) + 1 slack = 1536 + 1 = 1537
	assert b_393k.reserved_pages == 1537

	// Total KV pool sized for 6 concurrent 393k slots
	total_kv_pages := 6 * b_393k.reserved_pages // 9,222 pages
	assert total_kv_pages == 9222

	b_10k := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:     6000
		max_tokens:        4000
		page_size:         page_size
		model_max_seq_len: model_max
	})
	assert !b_10k.exceeds_model_limit
	assert b_10k.max_context_tokens == 10000
	// ceil(10000 / 256) + 1 slack = 40 + 1 = 41
	assert b_10k.reserved_pages == 41

	slots_393k := total_kv_pages / b_393k.reserved_pages
	slots_10k := total_kv_pages / b_10k.reserved_pages
	assert slots_393k == 6, 'expected exactly 6 slots @ 393k, got ${slots_393k}'
	assert slots_10k >= 200, 'expected >= 200 slots @ 10k, got ${slots_10k}'

	// Verify via AdmissionAccounting.admit() directly:
	mut acct_393k := infra.new_admission_accounting()
	mut fifo_393k := []infra.WaitingJob{cap: 10}
	for i := 0; i < 10; i++ {
		fifo_393k << infra.WaitingJob{
			job_id:             i + 1
			prompt_left:        389120
			max_new:            4096
			submit_seq:         i + 1
			reserved_pages:     b_393k.reserved_pages
			max_context_tokens: b_393k.max_context_tokens
		}
	}
	res_393k := acct_393k.admit(infra.StepCtxMirror{
		waiting_fifo: fifo_393k
		running_set:  map[int]bool{}
		page_budget:  total_kv_pages
		max_batch:    512
		page_size:    page_size
		draft_width:  0
		sched_mode:   'continuous'
		step_index:   1
	})
	assert res_393k.admitted.len == 6, 'admission @ 393k expected 6, got ${res_393k.admitted.len}'
	assert res_393k.forced.len == 0
	assert res_393k.admitted.len * b_393k.reserved_pages <= total_kv_pages

	mut acct_10k := infra.new_admission_accounting()
	mut fifo_10k := []infra.WaitingJob{cap: 300}
	for i := 0; i < 300; i++ {
		fifo_10k << infra.WaitingJob{
			job_id:             i + 1
			prompt_left:        6000
			max_new:            4000
			submit_seq:         i + 1
			reserved_pages:     b_10k.reserved_pages
			max_context_tokens: b_10k.max_context_tokens
		}
	}
	res_10k := acct_10k.admit(infra.StepCtxMirror{
		waiting_fifo: fifo_10k
		running_set:  map[int]bool{}
		page_budget:  total_kv_pages
		max_batch:    512
		page_size:    page_size
		draft_width:  0
		sched_mode:   'continuous'
		step_index:   1
	})
	assert res_10k.admitted.len == slots_10k && res_10k.admitted.len >= 200, 'admission @ 10k expected ${slots_10k} (>=200), got ${res_10k.admitted.len}'
	assert res_10k.forced.len == 0
	assert res_10k.admitted.len * b_10k.reserved_pages <= total_kv_pages

	// 2B. Monotonic slot scaling: max_ctx_1 < max_ctx_2 => slots_1 >= slots_2
	ctx_ladder := [1024, 2048, 4096, 8192, 10000, 16384, 32768, 65536, 131072, 262144, 393216]
	mut prev_slots := 1_000_000_000
	mut prev_ctx := 0
	for target_ctx in ctx_ladder {
		out_toks := if target_ctx > 1024 { 512 } else { 256 }
		prompt_toks := target_ctx - out_toks
		b := policy.compute_request_context_budget(policy.RequestBudgetInput{
			prompt_tokens:     prompt_toks
			max_tokens:        out_toks
			page_size:         page_size
			model_max_seq_len: model_max
		})
		assert b.max_context_tokens == target_ctx
		assert b.reserved_pages > 0
		slots := total_kv_pages / b.reserved_pages
		assert target_ctx > prev_ctx
		assert slots <= prev_slots, 'monotonicity violated: ctx ${prev_ctx}->${target_ctx} gave slots ${prev_slots}->${slots}'
		prev_slots = slots
		prev_ctx = target_ctx
	}

	// 2C. Sum(reserved_pages) <= total_kv_pages across heterogeneous PRNG admission workload
	mut rng := new_math_rng(0xB0D6E7_0002)
	mut acct := infra.new_admission_accounting()
	mut running_reserved := 0
	mut running_set := map[int]bool{}
	mut running_jobs_res := map[int]int{}
	mut waiting := []infra.WaitingJob{}
	mut next_jid := 1

	for step := u64(1); step <= 200; step++ {
		// Retire some running jobs randomly
		mut to_retire := []int{}
		for jid, _ in running_set {
			if rng.next_int(4) == 0 {
				to_retire << jid
			}
		}
		for jid in to_retire {
			running_reserved -= running_jobs_res[jid]
			running_set.delete(jid)
			running_jobs_res.delete(jid)
			acct.retire(jid)
		}
		// Submit 1..4 heterogeneous jobs
		n_new := 1 + rng.next_int(4)
		for _ in 0 .. n_new {
			pt_toks := 128 + rng.next_int(60000)
			max_out := 64 + rng.next_int(8192)
			cached := rng.next_int(pt_toks / 2 + 1)
			b := policy.compute_request_context_budget(policy.RequestBudgetInput{
				prompt_tokens:        pt_toks
				cached_prefix_tokens: cached
				max_tokens:           max_out
				draft_tokens:         rng.next_int(8)
				page_size:            page_size
				model_max_seq_len:    model_max
			})
			assert !b.exceeds_model_limit
			waiting << infra.WaitingJob{
				job_id:             next_jid
				prompt_left:        pt_toks - cached
				max_new:            b.effective_max_output
				submit_seq:         next_jid
				reserved_pages:     b.reserved_pages
				max_context_tokens: b.max_context_tokens
			}
			next_jid++
		}

		avail := total_kv_pages - running_reserved
		assert avail >= 0
		res := acct.admit(infra.StepCtxMirror{
			waiting_fifo: waiting
			running_set:  running_set
			page_budget:  avail
			max_batch:    128
			page_size:    page_size
			draft_width:  0
			sched_mode:   'continuous'
			step_index:   step
		})

		// Non-forced admissions must NEVER exceed avail (and thus total_kv_pages)
		mut admitted_set := map[int]bool{}
		mut forced_set := map[int]bool{}
		for fid in res.forced {
			forced_set[fid] = true
		}
		mut new_non_forced_pages := 0
		for aid in res.admitted {
			admitted_set[aid] = true
			for wj in waiting {
				if wj.job_id == aid {
					if aid !in forced_set {
						new_non_forced_pages += wj.reserved_pages
						running_reserved += wj.reserved_pages
						running_set[aid] = true
						running_jobs_res[aid] = wj.reserved_pages
					} else {
						// Loop would preempt victims to cover forced_deficit; verify deficit is non-negative.
						assert res.forced_deficit > 0
						acct.retire(aid)
					}
					break
				}
			}
		}
		assert new_non_forced_pages <= avail, 'step ${step}: non-forced admission ${new_non_forced_pages} > avail ${avail}'
		assert running_reserved <= total_kv_pages, 'step ${step}: sum(reserved_pages)=${running_reserved} > total=${total_kv_pages}'

		// Remove admitted from waiting FIFO
		mut next_wait := []infra.WaitingJob{cap: waiting.len}
		for wj in waiting {
			if wj.job_id !in admitted_set {
				next_wait << wj
			}
		}
		waiting = next_wait.clone()
	}
}

// ============================================================================
// 3. Speculative Rejection Sampling Distribution Theorem
// ============================================================================

fn normalize_probs(raw []f64) []f64 {
	mut sum := 0.0
	for v in raw {
		assert v >= 0.0
		sum += v
	}
	assert sum > 0.0
	mut out := []f64{len: raw.len}
	for i, v in raw {
		out[i] = v / sum
	}
	return out
}

fn sample_categorical(probs []f64, u f64) int {
	mut acc := 0.0
	for i := 0; i < probs.len; i++ {
		acc += probs[i]
		if u < acc {
			return i
		}
	}
	return probs.len - 1
}

// Exact speculative rejection sampling step (Leviathan et al. 2023):
//   1. Draw x ~ q
//   2. Accept x with prob min(1, p(x) / q(x))
//   3. On reject, draw from normalized residual r(y) = max(0, p(y) - q(y)) / Z
fn spec_rejection_sample_draw(p []f64, q []f64, residual []f64, mut rng MathRng) int {
	x := sample_categorical(q, rng.next_f64())
	accept_prob := if q[x] > 0.0 {
		ratio := p[x] / q[x]
		if ratio < 1.0 { ratio } else { 1.0 }
	} else {
		0.0
	}
	if rng.next_f64() < accept_prob {
		return x
	}
	return sample_categorical(residual, rng.next_f64())
}

fn test_math_speculative_rejection_sampling_theorem() {
	// Test 4 diverse skewed (p, q) pairs including zero-support edge cases
	p_cases := [
		normalize_probs([0.55, 0.25, 0.10, 0.05, 0.03, 0.015, 0.005, 0.0]),
		normalize_probs([0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.20]),
		normalize_probs([0.70, 0.00, 0.15, 0.00, 0.10, 0.05]),
		normalize_probs([0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125]),
	]
	q_cases := [
		normalize_probs([0.10, 0.10, 0.15, 0.20, 0.20, 0.15, 0.05, 0.05]),
		normalize_probs([0.60, 0.15, 0.10, 0.05, 0.04, 0.03, 0.02, 0.01]),
		normalize_probs([0.05, 0.40, 0.05, 0.30, 0.00, 0.20]),
		normalize_probs([0.80, 0.05, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02]),
	]

	n_draws := 50_000
	mut rng := new_math_rng(0x5BEC_0003)

	for ci := 0; ci < p_cases.len; ci++ {
		p := p_cases[ci]
		q := q_cases[ci]
		k := p.len
		assert q.len == k

		// Compute residual distribution r(y) = max(0, p(y) - q(y)) / Z
		mut res_raw := []f64{len: k}
		mut z := 0.0
		mut total_accept := 0.0
		for i := 0; i < k; i++ {
			diff := p[i] - q[i]
			if diff > 0.0 {
				res_raw[i] = diff
				z += diff
			}
			total_accept += if p[i] < q[i] { p[i] } else { q[i] }
		}
		// Fundamental identity: 1 - sum(min(p, q)) == sum(max(0, p - q)) == TV(p, q)
		assert math.abs((1.0 - total_accept) - z) < 1e-12, 'case ${ci}: 1 - accept != Z'

		mut residual := []f64{len: k}
		if z > 0.0 {
			for i := 0; i < k; i++ {
				residual[i] = res_raw[i] / z
			}
		}

		// Analytical exactness theorem: P(out = i) == p(i) for every i
		for i := 0; i < k; i++ {
			p_acc_i := if q[i] > 0.0 {
				ratio := p[i] / q[i]
				q[i] * (if ratio < 1.0 { ratio } else { 1.0 })
			} else {
				0.0
			}
			p_rej_i := (1.0 - total_accept) * residual[i]
			assert math.abs((p_acc_i + p_rej_i) - p[i]) < 1e-12, 'case ${ci} tok ${i}: analytical mismatch'
		}

		// Empirical Monte Carlo proof over 50,000 draws: TV(empirical, p) < 0.015
		mut counts := []int{len: k, init: 0}
		for _ in 0 .. n_draws {
			tok := spec_rejection_sample_draw(p, q, residual, mut rng)
			counts[tok]++
		}
		mut tv := 0.0
		for i := 0; i < k; i++ {
			emp := f64(counts[i]) / f64(n_draws)
			tv += math.abs(emp - p[i])
		}
		tv *= 0.5
		assert tv < 0.015, 'case ${ci}: empirical TV distance=${tv} >= 0.015'
	}
}

// ============================================================================
// 4. SuffixTree & ReplaySAM Exact Longest-Suffix Optimality
// ============================================================================

// Brute-force O(N^2) oracle for ReplaySAM:
// Finds the exact longest proper suffix of `tokens` that occurred earlier at some `prev_end < n - 1`
// with length >= min_match, and verifies the continuation returned by ReplaySAM is an exact valid
// earlier occurrence of that optimal length.
fn oracle_longest_suffix_len(tokens []u32, min_match int) int {
	n := tokens.len
	if n < min_match + 1 {
		return 0
	}
	mut best_len := 0
	for pos := 0; pos < n - 1; pos++ {
		mut m := 0
		for pos - m >= 0 && tokens[pos - m] == tokens[n - 1 - m] {
			m++
		}
		if m >= min_match && m > best_len {
			best_len = m
		}
	}
	return best_len
}

// Check if `cand_draft` is a valid continuation following SOME earlier occurrence of the
// length-`matched_len` suffix of `tokens`.
fn is_valid_suffix_continuation(tokens []u32, matched_len int, cand_draft []u32, want int) bool {
	n := tokens.len
	if matched_len <= 0 || cand_draft.len == 0 {
		return false
	}
	for pos := matched_len - 1; pos < n - 1; pos++ {
		mut ok := true
		for m := 0; m < matched_len; m++ {
			if tokens[pos - m] != tokens[n - 1 - m] {
				ok = false
				break
			}
		}
		if !ok {
			continue
		}
		best_start := pos + 1
		avail := n - best_start
		take := if want < avail { want } else { avail }
		if take != cand_draft.len {
			continue
		}
		mut draft_ok := true
		for i := 0; i < take; i++ {
			if tokens[best_start + i] != cand_draft[i] {
				draft_ok = false
				break
			}
		}
		if draft_ok {
			return true
		}
	}
	return false
}

// Brute-force O(N^2) oracle for SuffixTreeDrafter:
// Finds the exact longest suffix of `context` (slen in 1..min(context.len, max_depth-1))
// that appears in `corpus` with at least one continuation token (within `max_depth`),
// then greedily extends up to `max_len` by choosing a maximum-count continuation token
// whose frequency ratio >= min_conf.
fn oracle_suffix_tree_longest_match_len(corpus []u32, context []u32, max_depth int) int {
	max_ctx := if context.len < max_depth - 1 { context.len } else { max_depth - 1 }
	for slen := max_ctx; slen >= 1; slen-- {
		start := context.len - slen
		for i := 0; i + slen < corpus.len; i++ {
			mut ok := true
			for k := 0; k < slen; k++ {
				if corpus[i + k] != context[start + k] {
					ok = false
					break
				}
			}
			if ok {
				return slen
			}
		}
	}
	return 0
}

// Verify that `draft_out` produced by SuffixTreeDrafter is an exact optimal continuation
// for the longest matching suffix `slen` (handling ties cleanly when multiple next tokens
// share the exact maximum count).
fn verify_suffix_tree_continuation(corpus []u32, context []u32, max_depth int, max_len int, min_conf f32, draft_out []u32) bool {
	slen := oracle_suffix_tree_longest_match_len(corpus, context, max_depth)
	if slen == 0 {
		return draft_out.len == 0
	}
	// Walk step-by-step from the matched suffix, verifying each emitted token has maximal count
	// and conf >= min_conf, and stops precisely when no continuation meets min_conf or depth_lim.
	mut cur_prefix := context[context.len - slen..].clone()
	for step := 0; step < max_len; step++ {
		if cur_prefix.len >= max_depth {
			return draft_out.len == step
		}
		mut counts := map[u32]int{}
		mut total := 0
		plen := cur_prefix.len
		for i := 0; i + plen < corpus.len; i++ {
			mut ok := true
			for k := 0; k < plen; k++ {
				if corpus[i + k] != cur_prefix[k] {
					ok = false
					break
				}
			}
			if ok {
				nxt := corpus[i + plen]
				counts[nxt] = (counts[nxt] or { 0 }) + 1
				total++
			}
		}
		if total == 0 {
			return draft_out.len == step
		}
		mut max_c := 0
		for _, c in counts {
			if c > max_c {
				max_c = c
			}
		}
		conf := f32(max_c) / f32(total)
		if conf < min_conf {
			return draft_out.len == step
		}
		if step >= draft_out.len {
			return false
		}
		chosen := draft_out[step]
		chosen_c := counts[chosen] or { 0 }
		if chosen_c != max_c {
			return false
		}
		cur_prefix << chosen
	}
	return draft_out.len == max_len
}

fn test_math_suffix_tree_and_replay_sam_optimality() {
	mut rng := new_math_rng(0x5A3_74EE)
	min_match := 2
	want := 6
	max_depth := 12

	// 100 random + adversarial sequences
	for trial := 0; trial < 100; trial++ {
		mut seq := []u32{}
		if trial == 0 {
			// Adversarial: all identical tokens
			seq = []u32{len: 32, init: u32(7)}
		} else if trial == 1 {
			// Adversarial: strictly periodic [1, 2, 1, 2, ...]
			for i := 0; i < 40; i++ {
				seq << u32((i % 2) + 1)
			}
		} else if trial == 2 {
			// Adversarial: no repeats at all (all unique)
			for i := 0; i < 30; i++ {
				seq << u32(i + 1)
			}
		} else if trial == 3 {
			// Adversarial: Fibonacci-like word over {1, 2}
			mut a := [u32(1)]
			mut b := [u32(1), 2]
			for b.len < 48 {
				mut c := b.clone()
				c << a
				a = b.clone()
				b = c.clone()
			}
			seq = b[..48].clone()
		} else if trial == 4 {
			// Adversarial: long repeated suffix at very end
			seq = [u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7]
		} else {
			// Random sequences across varying alphabet sizes (2, 3, 4, 8, 16)
			alphabets := [2, 3, 4, 8, 16]
			alpha := alphabets[trial % alphabets.len]
			n := 16 + rng.next_int(48)
			seq = []u32{cap: n}
			for _ in 0 .. n {
				seq << u32(1 + rng.next_int(alpha))
			}
		}

		// --- Part A: ReplaySAM exact longest-suffix optimality ---
		mut sam := replay.new_replay_sam(4096)
		sam.ingest(seq)
		sam_res, _ := sam.match_suffix_sam_with_pos(min_match, want, false)
		oracle_len := oracle_longest_suffix_len(seq, min_match)
		assert sam_res.matched == oracle_len, 'trial ${trial}: ReplaySAM matched=${sam_res.matched} != oracle=${oracle_len} (seq len=${seq.len})'
		if oracle_len > 0 {
			assert is_valid_suffix_continuation(seq, sam_res.matched, sam_res.draft, want), 'trial ${trial}: ReplaySAM continuation ${sam_res.draft} invalid for matched=${sam_res.matched}'
		} else {
			assert sam_res.draft.len == 0
		}

		// --- Part B: SuffixTreeDrafter exact longest-suffix & optimal continuation ---
		mut st := replay.new_suffix_tree_drafter(max_depth, 65536)
		st.ingest(seq)
		ctx_len := if seq.len > 6 { 6 } else { seq.len }
		ctx := seq[seq.len - ctx_len..].clone()
		st_out := st.draft(ctx, 4, f32(0.25))
		assert verify_suffix_tree_continuation(seq, ctx, max_depth, 4, f32(0.25), st_out), 'trial ${trial}: SuffixTreeDrafter output ${st_out} disagreed with O(N^2) oracle'
	}
}

// ============================================================================
// 5. JSON FSM Soundness, Completeness & Bitmask Soundness
// ============================================================================

fn test_math_json_fsm_soundness_and_completeness() {
	// 5A. 100% accept on comprehensive valid RFC 8259 JSON corpus
	valid_corpus := [
		'{}',
		'[]',
		'{"a":1}',
		'{"a":0,"b":-0,"c":42,"d":-42,"e":0.0,"f":-0.125,"g":1e10,"h":1E-10,"i":3.14159e+02}',
		'{"t":true,"f":false,"n":null}',
		'{"esc":"\\"\\\\\\/\\b\\f\\n\\r\\t\\u0000\\u0041\\u00e9\\uD83D\\uDE00"}',
		'{"utf8":"héllo 世界 🚀 привет"}',
		'[true, false, null, 0, -1, 2.5, "str", [], {}]',
		' \t\r\n { \n "nested" \t : \r\n [ { "k" : [ 1 , 2 , 3 ] } , { } , [ ] ] } \r\n ',
		'[[[[[[[[[[]]]]]]]]]]',
		'{"a":{"b":{"c":{"d":{"e":{"f":[1,2,{"g":true}]}}}}}}',
		'{"empty_key":"","spaces":"   ","zero_exp":0e0,"neg_zero_frac":-0.0e+0}',
	]
	for idx, s in valid_corpus {
		mut fsm := dfa.new_json_grammar_fsm()
		ok := fsm.feed_str(s)
		assert ok, 'valid[${idx}] rejected during feed: ${s}'
		assert fsm.complete(), 'valid[${idx}] not complete(): ${s}'
	}

	// 5B. 100% reject on invalid / truncated / trailing-garbage JSON corpus
	invalid_corpus := [
		'',
		'   ',
		'{',
		'[',
		'{"a":',
		'{"a":"unterminated',
		'{"a":1.',
		'{"a":1e',
		'{"a":1e+',
		'{"a":1e-',
		'{"a":tru',
		'{"a":fals',
		'{"a":nul',
		'{"a":"\\u12',
		'{"a":"\\u123G"}',
		'{"a":"\\x20"}',
		'{"a":"\\"}',
		'{}{}',
		'{}x',
		'[]1',
		'{"a":1} true',
		'[1,2],',
		'{1:2}',
		"{'a':1}",
		'{a:1}',
		'{"a":01}',
		'{"a":-01}',
		'{"a":+1}',
		'{"a":.5}',
		'{"a":1.}',
		'[1,]',
		'{"a":1,}',
		'[,1]',
		'{]',
		'[}',
		'{"a":NaN}',
		'{"a":Infinity}',
		'{"a":-Infinity}',
		'{"a":undefined}',
		'{"a":"raw\nnewline"}',
		'{"a":"raw\ttab"}',
		'{"a":"raw\x00nul"}',
		'{"a":truee}',
		'{"a":1 2}',
		'{"a":1 "b":2}',
	]
	for idx, s in invalid_corpus {
		mut fsm := dfa.new_json_grammar_fsm()
		ok := fsm.feed_str(s)
		accepted := ok && fsm.complete()
		assert !accepted, 'invalid[${idx}] was erroneously accepted: ${s}'
	}

	// 5C. Bitmask soundness & completeness at EVERY byte state of a rich JSON document
	mut vocab := []string{cap: 280}
	for b := 0; b < 256; b++ {
		vocab << [u8(b)].bytestr()
	}
	// Add multi-byte structural and adversarial tokens
	extra_toks := [
		'{"',
		'":',
		'",',
		'"}',
		']}',
		'true',
		'false',
		'null',
		'01',
		'-0.5',
		'1e+2',
		'\\n',
		'\\u0041',
		'\\uZZZZ',
		'\\x',
		'  ',
		'\r\n',
		'hello',
		'a"b',
		'1, 2]',
	]
	for t in extra_toks {
		vocab << t
	}

	sample_doc := '{"k1":"hi\\n\\u0041","k2":-0.25e+3,"k3":[true,false,null,{}],"k4":[]}'
	mut fsm := dfa.new_json_grammar_fsm()
	for pos := 0; pos <= sample_doc.len; pos++ {
		mask := grammar.compile_json_mask(fsm, vocab)
		for id, tok in vocab {
			mut probe := fsm
			oracle_ok := probe.feed_str(tok)
			masked_ok := mask.is_allowed(id)
			assert masked_ok == oracle_ok, 'pos=${pos} tok_id=${id} (${tok}): mask=${masked_ok} != oracle=${oracle_ok}'
		}
		if pos < sample_doc.len {
			assert fsm.feed_byte(sample_doc[pos]), 'sample_doc failed at pos=${pos}'
		}
	}
	assert fsm.complete()
}

// ============================================================================
// 6. Tokenizer Invertibility & Unigram Viterbi Optimality
// ============================================================================

fn build_math_test_bpe_tokenizer() tokenizer.BpeTokenizer {
	b2r, _ := tokenizer.build_byte_unicode()
	mut vocab := map[string]u32{}
	for b_int := 0; b_int < 256; b_int++ {
		r := b2r[u8(b_int)] or { rune(b_int) }
		vocab[r.str()] = u32(b_int)
	}
	// Add multi-char merges (ASCII + GPT-2 space prefix \u0120)
	sp := (b2r[u8(` `)] or { rune(` `) }).str()
	vocab['th'] = 256
	vocab['he'] = 257
	vocab['the'] = 258
	vocab[sp + 'the'] = 259
	vocab['in'] = 260
	vocab['ing'] = 261
	vocab['he'] = 257
	vocab['ll'] = 262
	vocab['lo'] = 263
	vocab['hello'] = 264
	vocab['<|im_start|>'] = 300
	vocab['<|im_end|>'] = 301

	merges := [
		't h',
		'th e',
		'${sp} the',
		'i n',
		'in g',
		'l l',
		'l o',
		'h e',
		'he ll',
		'hell o', // ignored because 'hell' not in vocab; harmless
	]
	added := {
		'<|im_start|>': u32(300)
		'<|im_end|>':   u32(301)
	}
	return tokenizer.new_bpe_tokenizer(vocab, merges, added)
}

fn build_math_test_unigram_tokenizer() tokenizer.UnigramTokenizer {
	mut pieces := []tokenizer.UnigramPiece{cap: 300}
	pieces << tokenizer.UnigramPiece{ token: '<pad>', score: 0.0 }
	pieces << tokenizer.UnigramPiece{ token: '<eos>', score: 0.0 }
	pieces << tokenizer.UnigramPiece{ token: '<bos>', score: 0.0 }
	pieces << tokenizer.UnigramPiece{ token: '<unk>', score: 0.0 }
	// Full <0x00>..<0xFF> byte fallback table for lossless UTF-8 roundtrip
	for b := 0; b < 256; b++ {
		pieces << tokenizer.UnigramPiece{
			token: '<0x${u8(b):02X}>'
			score: -20.0
		}
	}
	// Normal unigram pieces including SPIECE_UNDERLINE
	sp := tokenizer.spiece_underline
	pieces << tokenizer.UnigramPiece{ token: sp, score: -3.0 }
	pieces << tokenizer.UnigramPiece{ token: 'a', score: -4.0 }
	pieces << tokenizer.UnigramPiece{ token: 'b', score: -4.0 }
	pieces << tokenizer.UnigramPiece{ token: 'c', score: -4.0 }
	pieces << tokenizer.UnigramPiece{ token: 'd', score: -4.0 }
	pieces << tokenizer.UnigramPiece{ token: 'ab', score: -1.2 }
	pieces << tokenizer.UnigramPiece{ token: 'bc', score: -1.0 }
	pieces << tokenizer.UnigramPiece{ token: 'cd', score: -1.1 }
	// Trap for greedy longest-match: 'abc' has terrible score -9.0 while 'a' + 'bc' = -5.0
	// and 'ab' + 'cd' = -2.3 beats 'abc' + 'd' = -13.0!
	pieces << tokenizer.UnigramPiece{ token: 'abc', score: -9.0 }
	pieces << tokenizer.UnigramPiece{ token: 'bcd', score: -8.5 }
	pieces << tokenizer.UnigramPiece{ token: 'abcd', score: -10.5 }
	pieces << tokenizer.UnigramPiece{ token: sp + 'a', score: -2.5 }
	pieces << tokenizer.UnigramPiece{ token: sp + 'ab', score: -1.5 }
	pieces << tokenizer.UnigramPiece{ token: sp + 'abc', score: -9.5 }
	pieces << tokenizer.UnigramPiece{ token: 'hello', score: -1.0 }
	pieces << tokenizer.UnigramPiece{ token: sp + 'hello', score: -0.8 }
	pieces << tokenizer.UnigramPiece{ token: sp + 'world', score: -0.9 }
	return tokenizer.new_unigram_tokenizer_from_pieces(pieces)
}

struct DfsBest {
mut:
	score f64 = -1.0e30
	found bool
}

// Exhaustive DFS over ALL valid vocabulary segmentations of `norm` (codepoint-aligned)
// returning the global maximum log-probability score.
fn dfs_max_unigram_score(utok &tokenizer.UnigramTokenizer, norm string, bounds []int, ci int, cur_score f64, mut res DfsBest) {
	m := bounds.len - 1
	if ci == m {
		if !res.found || cur_score > res.score {
			res.score = cur_score
			res.found = true
		}
		return
	}
	byte_start := bounds[ci]
	for cj := ci + 1; cj <= m; cj++ {
		byte_end := bounds[cj]
		sub := norm[byte_start..byte_end]
		if id := utok.vocab[sub] {
			sc := utok.pieces[id].score
			dfs_max_unigram_score(utok, norm, bounds, cj, cur_score + sc, mut res)
		}
	}
}

fn greedy_longest_unigram_score(utok &tokenizer.UnigramTokenizer, norm string, bounds []int) (f64, bool) {
	m := bounds.len - 1
	mut ci := 0
	mut total := 0.0
	for ci < m {
		byte_start := bounds[ci]
		mut matched := false
		for cj := m; cj > ci; cj-- {
			byte_end := bounds[cj]
			sub := norm[byte_start..byte_end]
			if id := utok.vocab[sub] {
				total += utok.pieces[id].score
				ci = cj
				matched = true
				break
			}
		}
		if !matched {
			return 0.0, false
		}
	}
	return total, true
}

fn test_math_tokenizer_invertibility_and_viterbi_optimality() {
	// 6A. BPE invertibility & StreamDecoder 1-token-at-a-time equivalence
	mut bpe := build_math_test_bpe_tokenizer()
	test_strings := [
		'',
		' ',
		'a',
		'hello the world in testing!',
		"It's a test: don't, we're, they've, I'm, she'll, he'd.",
		'{"key": [1, 2, 3], "ok": true}\n\t\r\n',
		'Café naïve résumé — über', // 2-byte UTF-8
		'你好世界！日本語テスト 한국어', // 3-byte UTF-8
		'🚀🔥🎉👨‍👩‍👧👍🏽', // 4-byte UTF-8 emojis & ZWJ
		'Mix: ASCII + é + 中 + 🚀 + \n\n  end',
		'<|im_start|>user\nhello 🚀<|im_end|>',
	]

	for idx, s in test_strings {
		ids := bpe.encode(s)
		ids_ro := bpe.encode_readonly(s)
		assert ids == ids_ro, 'BPE[${idx}] encode != encode_readonly'
		batch_dec := bpe.decode(ids)
		assert batch_dec == s, 'BPE[${idx}] invertibility failed: got `${batch_dec}` != `${s}`'

		// StreamDecoder 1-token-at-a-time must equal batch decode (including split UTF-8 emojis!)
		mut sd := sched_core.new_stream_decoder(idx + 1, []string{})
		mut sb := strings.new_builder(s.len + 16)
		bpe_ref := &bpe
		detok := fn [bpe_ref] (toks []u32) string {
			return bpe_ref.decode(toks)
		}
		if ids.len == 0 {
			fr := sd.on_step(sched_core.StepOutput{
				job_id:     idx + 1
				new_tokens: []u32{}
				finished:   true
				step_index: 1
			}, detok)
			sb.write_string(fr.content)
		} else {
			for ti, tok_id in ids {
				is_last := ti == ids.len - 1
				fr := sd.on_step(sched_core.StepOutput{
					job_id:     idx + 1
					new_tokens: [tok_id]
					finished:   is_last
					step_index: u64(ti + 1)
				}, detok)
				sb.write_string(fr.content)
			}
		}
		stream_dec := sb.str()
		assert stream_dec == batch_dec, 'BPE[${idx}] StreamDecoder != batch decode: `${stream_dec}` != `${batch_dec}`'
	}

	// 6B. Unigram invertibility across ASCII, multi-byte UTF-8, emojis, and edge strings
	utok := build_math_test_unigram_tokenizer()
	unigram_rt_strings := [
		'',
		'a',
		'abcd',
		'hello world',
		'ab cd abcd',
		'Café naïve',
		'你好世界',
		'🚀🔥🎉',
		'hello 🚀 world 中!',
	]
	for idx, s in unigram_rt_strings {
		ids := utok.encode(s)
		dec := utok.decode(ids)
		assert dec == s, 'Unigram[${idx}] invertibility failed: got `${dec}` != `${s}`'
	}

	// 6C. Unigram Viterbi exact optimality proof vs exhaustive DFS over ALL valid segmentations
	viterbi_cases := [
		'abcd',
		'abc',
		'bcd',
		'ab cd',
		'a b c d',
		'abcdabcd',
		'abc bcd',
		'ababab',
		'cabcd',
	]
	mut saw_greedy_suboptimal := false
	for idx, s in viterbi_cases {
		norm := utok.normalize_spiece_seg(s, utok.add_dummy_pfx)
		// Build UTF-8 codepoint boundaries
		mut bounds := []int{}
		mut pos := 0
		for pos < norm.len {
			bounds << pos
			b := norm[pos]
			step := if b < 0x80 {
				1
			} else if (b & 0xE0) == 0xC0 {
				2
			} else if (b & 0xF0) == 0xE0 {
				3
			} else if (b & 0xF8) == 0xF0 {
				4
			} else {
				1
			}
			pos += step
		}
		bounds << norm.len

		mut oracle_res := DfsBest{}
		dfs_max_unigram_score(&utok, norm, bounds, 0, 0.0, mut oracle_res)
		assert oracle_res.found, 'Viterbi[${idx}] `${s}`: expected valid segmentation'
		oracle_best := oracle_res.score

		ids := utok.encode(s)
		mut vit_score := 0.0
		mut recon := strings.new_builder(norm.len)
		for id in ids {
			assert int(id) < utok.pieces.len
			vit_score += utok.pieces[id].score
			recon.write_string(utok.pieces[id].token)
		}
		assert recon.str() == norm, 'Viterbi[${idx}] `${s}`: reconstructed `${recon.str()}` != `${norm}`'
		assert vit_score >= oracle_best - 1e-12, 'Viterbi[${idx}] `${s}`: vit_score=${vit_score} < oracle_best=${oracle_best}'
		assert math.abs(vit_score - oracle_best) < 1e-12, 'Viterbi[${idx}] `${s}`: vit_score=${vit_score} != oracle_best=${oracle_best}'

		greedy_score, g_ok := greedy_longest_unigram_score(&utok, norm, bounds)
		if g_ok && greedy_score < vit_score - 1e-6 {
			saw_greedy_suboptimal = true
		}
	}
	assert saw_greedy_suboptimal, 'expected at least one case where greedy longest-match is strictly suboptimal vs Viterbi'
}
