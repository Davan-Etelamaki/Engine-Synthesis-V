// Scope: Server prefill/decode CUDA-graph policy and prefill performance-flag gates.
// Targets: scheduler.select_graph_bucket, model.can_use_cuda_graph_for_rows, graph_bucket_slot_key,
//          prefill_chunk_forward_len, and model.should_use_nvfp4_paged_prefill_gqa_tc.
// Invariants: Prefill never replays a CUDA graph even when graph_buckets are configured and use_cuda_graph is forced true;
//             decode graphs only when buckets are configured, the row shape matches a bucket, and no exclusion guard applies.
module server

import config
import model
import scheduler

fn test_graph_bucket_selection_and_prefill_decode_decision() {
	cfg_on := config.RuntimeConfig{}
	cfg_off := config.RuntimeConfig{
		graph_buckets: []int{}
	}
	assert cfg_on.graph_buckets.len > 0
	assert cfg_off.graph_buckets.len == 0
	config.validate_config(cfg_off) or { panic('empty graph_buckets must validate: ${err}') }

	// Bucket selection: smallest configured bucket >= rows, 0 when none can hold the row set.
	buckets := cfg_on.graph_buckets
	assert scheduler.select_graph_bucket(1, buckets) == 1
	assert scheduler.select_graph_bucket(2, buckets) == 2
	assert scheduler.select_graph_bucket(3, buckets) == 4
	assert scheduler.select_graph_bucket(5, buckets) == 6
	assert scheduler.select_graph_bucket(7, buckets) == 8
	assert scheduler.select_graph_bucket(17, buckets) == 32
	assert scheduler.select_graph_bucket(256, buckets) == 256
	assert scheduler.select_graph_bucket(257, buckets) == 0
	assert scheduler.select_graph_bucket(1, cfg_off.graph_buckets) == 0
	assert scheduler.select_graph_bucket(64, cfg_off.graph_buckets) == 0

	// Decode with buckets configured: server expression enables use_cuda_graph only when
	// not first prefill, not a prefill chunk, and no candidate scoring.
	for first_prefill in [false, true] {
		for inp_prefill in [false, true] {
			server_use_graph := buckets.len > 0 && !first_prefill && !inp_prefill
			rows := 1
			bucket := scheduler.select_graph_bucket(rows, buckets)
			can_graph := model.can_use_cuda_graph_for_rows(rows, 1, bucket, false, false, false,
				false, false, server_use_graph, inp_prefill, false, false, false)
			expected := !first_prefill && !inp_prefill
			assert can_graph == expected, 'rows=1 first_prefill=${first_prefill} inp_prefill=${inp_prefill}'
		}
	}
	// Decode shapes that match configured buckets are graph-eligible.
	bucket_2 := scheduler.select_graph_bucket(2, buckets)
	assert model.can_use_cuda_graph_for_rows(2, 2, bucket_2, false, false, false, false, false,
		true, false, false, false, false)
	bucket_8 := scheduler.select_graph_bucket(8, buckets)
	assert model.can_use_cuda_graph_for_rows(8, 8, bucket_8, false, false, false, false, false,
		true, false, false, false, false)
	bucket_4 := scheduler.select_graph_bucket(3, buckets)
	assert model.can_use_cuda_graph_for_rows(3, 1, bucket_4, false, false, false, false, false,
		true, false, false, false, false)

	// Prefill must be a no-op for CUDA graphs even if use_cuda_graph is forced true on
	// a matching bucket (the server prefill sites pass the literal false; the model policy
	// independently rejects is_prefill so a miswired caller cannot capture a prefill graph).
	assert !model.can_use_cuda_graph_for_rows(1, 1, 1, false, false, false, false, false, true,
		true, false, false, false)
	assert !model.can_use_cuda_graph_for_rows(4, 2, 4, false, false, false, false, false, true,
		true, false, false, false)
	assert !model.can_use_cuda_graph_for_rows(1, 1, 1, false, false, false, false, false, false,
		true, false, false, false)

	// Buckets disabled: decode expression yields use_cuda_graph=false and no bucket exists.
	server_decode_off := cfg_off.graph_buckets.len > 0 && !false && !false
	assert !server_decode_off
	off_bucket := scheduler.select_graph_bucket(1, cfg_off.graph_buckets)
	assert off_bucket == 0
	assert !model.can_use_cuda_graph_for_rows(1, 1, off_bucket, false, false, false, false, false,
		server_decode_off, false, false, false, false)
	// Even if a stale nonzero bucket is passed, use_cuda_graph=false blocks graph replay.
	assert !model.can_use_cuda_graph_for_rows(1, 1, 1, false, false, false, false, false, false,
		false, false, false, false)
}

fn test_cuda_graph_policy_guard_matrix_and_slot_key() {
	// Baseline eligible decode shape: rows=1 bsz=1 bucket=1.
	assert model.can_use_cuda_graph_for_rows(1, 1, 1, false, false, false, false, false, true,
		false, false, false, false)
	// dry_run blocks graph capture/replay.
	assert !model.can_use_cuda_graph_for_rows(1, 1, 1, false, true, false, false, false, true,
		false, false, false, false)
	// image_spans blocks graph.
	assert !model.can_use_cuda_graph_for_rows(1, 1, 1, false, false, true, false, false, true,
		false, false, false, false)
	// profiler active blocks graph.
	assert !model.can_use_cuda_graph_for_rows(1, 1, 1, false, false, false, true, false, true,
		false, false, false, false)
	// async attention blocks graph.
	assert !model.can_use_cuda_graph_for_rows(1, 1, 1, false, false, false, false, true, true,
		false, false, false, false)
	// PLE loaded requires gpu_ready.
	assert !model.can_use_cuda_graph_for_rows(1, 1, 1, false, false, false, false, false, true,
		false, true, false, false)
	assert model.can_use_cuda_graph_for_rows(1, 1, 1, false, false, false, false, false, true,
		false, true, true, false)
	// Candidate scoring blocks graph.
	assert !model.can_use_cuda_graph_for_rows(1, 1, 1, false, false, false, false, false, true,
		false, false, false, true)
	// Bucket must exist and rows must fit within it.
	assert !model.can_use_cuda_graph_for_rows(1, 1, 0, false, false, false, false, false, true,
		false, false, false, false)
	assert !model.can_use_cuda_graph_for_rows(4, 1, 2, false, false, false, false, false, true,
		false, false, false, false)
	assert model.can_use_cuda_graph_for_rows(2, 1, 2, false, false, false, false, false, true,
		false, false, false, false)
	// Wide multi-row bsz=1 is limited to 16 rows; batch decode is limited to 64 rows.
	assert model.can_use_cuda_graph_for_rows(16, 1, 16, false, false, false, false, false, true,
		false, false, false, false)
	assert !model.can_use_cuda_graph_for_rows(17, 1, 32, false, false, false, false, false, true,
		false, false, false, false)
	assert model.can_use_cuda_graph_for_rows(64, 8, 64, false, false, false, false, false, true,
		false, false, false, false)
	assert !model.can_use_cuda_graph_for_rows(65, 8, 128, false, false, false, false, false, true,
		false, false, false, false)
	// Tree verify is allowed only up to 16 rows.
	assert model.can_use_cuda_graph_for_rows(16, 1, 16, true, false, false, false, false, true,
		false, false, false, false)
	assert !model.can_use_cuda_graph_for_rows(17, 1, 32, true, false, false, false, false, true,
		false, false, false, false)
	// Batch > 1 allows a bounded number of extra verify rows above bsz (<=64 rows)
	// but rejects a row count below bsz or above the configured bucket.
	assert model.can_use_cuda_graph_for_rows(3, 2, 4, false, false, false, false, false, true,
		false, false, false, false)
	assert !model.can_use_cuda_graph_for_rows(1, 2, 2, false, false, false, false, false, true,
		false, false, false, false)
	assert !model.can_use_cuda_graph_for_rows(3, 2, 2, false, false, false, false, false, true,
		false, false, false, false)

	// Slot key only splits when bsz==1, rows>1, PLE loaded, and a nonzero slot is given.
	assert model.graph_bucket_slot_key(1, 1, true, 7) == 0
	assert model.graph_bucket_slot_key(2, 2, true, 7) == 0
	assert model.graph_bucket_slot_key(1, 4, false, 7) == 0
	assert model.graph_bucket_slot_key(1, 4, true, 0) == 0
	assert model.graph_bucket_slot_key(1, 4, true, 7) == 7
}

fn test_prefill_chunk_length_and_nvfp4_prefill_gate() {
	// prefill_chunk_forward_len: non-positive unsynced is 0; a trailing final chunk
	// forwards one fewer token (last token becomes the decode step) unless more remains.
	assert prefill_chunk_forward_len(0, false) == 0
	assert prefill_chunk_forward_len(-5, true) == 0
	assert prefill_chunk_forward_len(10, true) == 10
	assert prefill_chunk_forward_len(10, false) == 9
	assert prefill_chunk_forward_len(1, false) == 0
	assert prefill_chunk_forward_len(2, false) == 1

	// NVFP4 paged prefill GQA TensorCore gate: positive case.
	assert model.should_use_nvfp4_paged_prefill_gqa_tc(true, false, 1, 1, 128, 32, 4, true, true)
	assert model.should_use_nvfp4_paged_prefill_gqa_tc(false, true, 1, 1, 256, 24, 3, true, true)
	// Gate failures one factor at a time.
	assert !model.should_use_nvfp4_paged_prefill_gqa_tc(false, false, 1, 1, 128, 32, 4, true, true)
	assert !model.should_use_nvfp4_paged_prefill_gqa_tc(true, false, 0, 1, 128, 32, 4, true, true)
	assert !model.should_use_nvfp4_paged_prefill_gqa_tc(true, false, 1, 2, 128, 32, 4, true, true)
	assert !model.should_use_nvfp4_paged_prefill_gqa_tc(true, false, 1, 1, 512, 32, 4, true, true)
	assert !model.should_use_nvfp4_paged_prefill_gqa_tc(true, false, 1, 1, 128, 32, 0, true, true)
	assert !model.should_use_nvfp4_paged_prefill_gqa_tc(true, false, 1, 1, 128, 30, 4, true, true)
	// GQA group ratio 9 (>8) is rejected; ratio 8 is accepted.
	assert !model.should_use_nvfp4_paged_prefill_gqa_tc(true, false, 1, 1, 128, 36, 4, true, true)
	assert model.should_use_nvfp4_paged_prefill_gqa_tc(true, false, 1, 1, 128, 32, 4, true, true)
	assert !model.should_use_nvfp4_paged_prefill_gqa_tc(true, false, 1, 1, 128, 32, 4, false, true)
	assert !model.should_use_nvfp4_paged_prefill_gqa_tc(true, false, 1, 1, 128, 32, 4, true, false)
}
