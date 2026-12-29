// Scope: Scheduler decode page-fence failure handling.
// Targets: tag_decode_page_fences fault-once behavior and job abort.
// Invariants: invalid page id yields exactly one fault and marks the job faulted.
module core

import config
import draft.store
import kv.core as kv_core

fn test_decode_fence_failure_faults_once_and_aborts_job() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 2
		max_seq_len:    4096
		gdn_staged:     true
	})
	mut st := store.new_mmap_store('', 1024)
	mut pt := kv_core.new_page_table(32, 256, true, true)
	mut s := new_scheduler(cs, unsafe { &st }, &pt)
	_ = s.submit_request(SubmitReq{ prompt_tokens: [u32(1), 2, 3], max_new_tokens: 4 }) or {
		panic(err)
	}
	mut outputs := []StepOutput{}
	ok := s.tag_decode_page_fences(0, [0, -1, 1], 9, 0, mut outputs)
	assert !ok
	assert outputs.len == 1
	assert s.jobs[0].faulted
}
