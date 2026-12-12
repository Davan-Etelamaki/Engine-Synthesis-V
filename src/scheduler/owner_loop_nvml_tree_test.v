module scheduler

import config
import draft
import kv
import substrate
import time

struct TreeVerifyProbe {
mut:
	step_n       int
	seen_parents [][]i32
}

fn test_owner_loop_read_nvml_sample_cached_nonblocking() {
	mut pt := kv.new_page_table(16, 16, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)

	// Mark refresh inflight so read_nvml_sample_cached returns cached sample immediately without spawning
	ol.nvml_cache_mu.@lock()
	ol.nvml_refresh_inflight = true
	ol.nvml_cached_sample = substrate.NvmlSample{
		available: true
		temp_c:    68
		power_w:   310.0
	}
	ol.nvml_cache_mu.unlock()

	t0 := time.sys_mono_now()
	s := ol.read_nvml_sample_cached()
	dt_us := f64(time.sys_mono_now() - t0) / 1000.0
	assert s.available
	assert s.temp_c == 68
	assert dt_us < 1000.0 // < 1 ms (typically < 1 us)
	ol.nvml_cache_mu.@lock()
	ol.nvml_refresh_inflight = false
	ol.nvml_cache_mu.unlock()
}

fn test_scheduler_forwards_tree_draft_parents_and_emits_winning_branch() {
	mut pt := kv.new_page_table(64, 16, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size:        4
		draft_mode:            'dflash'
		draft_tokens:          4
		spec_tree_enabled:     true
		kv_codec:              'tree_verify'
		gs_mmap_enabled:       false
		suffix_replay_enabled: false
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)

	mut probe := &TreeVerifyProbe{}
	sched.set_forward_fn(fn [mut probe] (inp ForwardVerifyInput) !ForwardVerifyOutput {
		if inp.is_prefill {
			return ForwardVerifyOutput{}
		}
		cur := probe.step_n
		probe.step_n++
		probe.seen_parents << inp.draft_parents.clone()
		if cur == 0 {
			// Step 0: emit root token 100 and propose a 4-node tree (2 depth-1 forks + 2 depth-2 children)
			return ForwardVerifyOutput{
				accepted_count: 0
				next_token:     u32(100)
				mtp_tokens:     [u32(200), 201, 300, 301]
				mtp_parents:    [i32(0), 0, 1, 2]
				finished:       false
			}
		}
		// Step 1: verify tree, winning branch is node 2 (201) -> node 4 (301) + bonus 400
		return ForwardVerifyOutput{
			accepted_count:  2
			accepted_tokens: [u32(201), 301]
			next_token:      u32(400)
			mtp_tokens:      [u32(500), 501]
			mtp_parents:     [i32(0), 0]
			finished:        false
		}
	})

	jid := sched.submit_request(SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4]
		max_new_tokens: 8
		temperature:    0.0
	}) or {
		assert false, 'submit failed: ${err}'
		return
	}

	// Prefill step
	_ = sched.step_batch() or {
		assert false, 'prefill step_batch failed: ${err}'
		return
	}
	// Decode step 0 (emits 100, stores mtp_tokens + mtp_parents)
	out0 := sched.step_batch() or {
		assert false, 'step 0 failed: ${err}'
		return
	}
	assert out0.len == 1 && out0[0].job_id == jid
	assert out0[0].new_tokens == [u32(100)]

	// Decode step 1 (must receive real draft_parents [0, 0, 1, 2] and emit winning branch [201, 301, 400])
	out1 := sched.step_batch() or {
		assert false, 'step 1 failed: ${err}'
		return
	}
	assert out1.len == 1 && out1[0].job_id == jid
	assert probe.seen_parents.len == 2
	assert probe.seen_parents[0].len == 0
	assert probe.seen_parents[1] == [i32(0), 0, 1, 2]
	assert out1[0].new_tokens == [u32(201), 301, 400]
}
