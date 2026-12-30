module cuda

import math
import sync
import time

#flag -I @VMODROOT/kernels/include
#include <es_kernels/types.h>
#include <es_kernels/common.h>

$if cuda ? {
	#include <es_cudart_compat.h>

	fn C.cudaDeviceSynchronize() int
	@[nonnull: 'pCaptureStatus']
	@[noescape: 'pCaptureStatus']
	fn C.cudaStreamIsCapturing(stream voidptr, pCaptureStatus voidptr) int
}

fn C.es_stream_graph_pin_begin(stream voidptr) int
fn C.es_stream_graph_pin_end(stream voidptr) int

pub fn stream_graph_pin_begin(stream Stream) int {
	$if cuda ? {
		return C.es_stream_graph_pin_begin(stream)
	}
	_ = stream
	return 0
}

pub fn stream_graph_pin_end(stream Stream) int {
	$if cuda ? {
		return C.es_stream_graph_pin_end(stream)
	}
	_ = stream
	return 0
}

pub fn device_synchronize() int {
	$if cuda ? {
		return C.cudaDeviceSynchronize()
	}
	return 0
}

// stream_is_capturing queries whether stream is actively capturing a CUDA graph.
// Fails closed (returns true) if cudaStreamIsCapturing reports an error.
pub fn stream_is_capturing(stream Stream) bool {
	$if cuda ? {
		mut status := int(0)
		rc := C.cudaStreamIsCapturing(stream, unsafe { voidptr(&status) })
		if rc != 0 {
			eprintln('[cuda.graph] WARN: cudaStreamIsCapturing failed: rc=${rc}; assuming capturing (fail-closed)')
			return true
		}
		return status != 0
	}
	_ = stream
	return false
}

pub fn stream_begin_capture(stream Stream) int {
	$if cuda ? {
		return C.cudaStreamBeginCapture(stream, cuda_stream_capture_mode_relaxed)
	}
	_ = stream
	return 0
}

pub fn stream_end_capture_and_instantiate(stream Stream, out_graph &Graph, out_exec &GraphExec) int {
	$if cuda ? {
		mut gr := voidptr(unsafe { nil })
		rc_end := C.cudaStreamEndCapture(stream, unsafe { voidptr(&gr) })
		if rc_end != 0 {
			return rc_end
		}
		mut ex := voidptr(unsafe { nil })
		rc_inst := C.cudaGraphInstantiate(unsafe { voidptr(&ex) }, gr, 0)
		if rc_inst != 0 {
			C.cudaGraphDestroy(gr)
			return rc_inst
		}
		rc_up := graph_upload(ex, stream)
		if rc_up != 0 {
			eprintln('[cuda.graph] graph_upload failed during instantiate: rc=${rc_up}')
		}
		unsafe {
			*out_graph = gr
			*out_exec = ex
		}
		return 0
	}
	_ = stream
	_ = out_graph
	_ = out_exec
	return 0
}

pub fn graph_upload(exec GraphExec, stream Stream) int {
	$if cuda ? {
		if exec != unsafe { nil } {
			return C.cudaGraphUpload(exec, stream)
		}
	}
	_ = exec
	_ = stream
	return 0
}

pub fn graph_launch(exec GraphExec, stream Stream) int {
	$if cuda ? {
		if exec != unsafe { nil } {
			return C.cudaGraphLaunch(exec, stream)
		}
	}
	_ = exec
	_ = stream
	return 0
}

pub fn graph_destroy_pair(graph Graph, exec GraphExec) {
	$if cuda ? {
		if exec != unsafe { nil } {
			C.cudaGraphExecDestroy(exec)
		}
		if graph != unsafe { nil } {
			C.cudaGraphDestroy(graph)
		}
	}
	_ = graph
	_ = exec
}

// CUDA Graph bucket capture & replay runner keyed by (bucket_rows, max_seq_pages)
// plus exact token width (':w<rows>') only when I-1 multi-row extents are armed
// (EXL3_DEV_EXTENTS); with the gate OFF keys and graphs are identical to before.
pub struct GraphBucketKey {
pub:
	bucket_rows            int
	max_seq_pages          int
	rows                   int    // 0 = legacy single-width key; >0 = exact capture width
	bsz                    int    // 0/1 = single-sequence; >1 = multi-lane batched decode
	full_greedy            bool   // true = graph captures layers + final collapse/norm + lm_head + cast + greedy argmax
	staged_gdn             bool   // true = GDN staged_mode=1 (writes stage_*), false = base_*
	use_qsa_topk           bool   // true = QSA top-K paged attention path active
	gdn_state_ef_enabled   bool   // true = GDN INT8 error-feedback decode path active
	long_kv                bool   // true = KV length >= 2048 (HBM-bound long context)
	photon_active          bool   // true = PHOTON coarse-to-fine page selection active
	slot_id                int    // >0 when verify_ckpt or multi-row PLE bakes slot0 into graph
	rope_pos_active        bool   // true = separate M-RoPE d_rope_positions active (non-fused KV append)
	dflash_active          bool   // true = DFlash2 target-layer tap active inside graph
	tree_verify            bool   // true = tree-verify QSA mask, GDN Strahler, PLE tree conv
	gdn_state_int8         bool   // true = GDN INT8 state path active
	gdn_state_f16          bool   // true = GDN FP16 state path active
	gdn_fp8s               bool   // true = GDN FP8s state path active
	hc_int8                bool   // true = HC INT8 mixer path active
	hc_int4                bool   // true = HC INT4 mixer path active
	sealkv_enabled         bool   // true = SealKV open-tail FP16 ring active
	lora_active            bool   // true = LoRA adapter stack active
	verify_ckpt_active     bool   // true = GDN verify checkpoint ring active
	proj_keep_active       bool   // true = GDN proj_keep arena active
	deltalog_verify_active bool   // true = GDN deltalog verify path active
	loop_passes            int    // >1 when looped transformer passes != 1
	kv_codec               string // non-empty when non-default KV codec selected
	gr_coop_enabled        bool   // true = cooperative GR mix path active
	power_mode             string // non-empty when non-default power mode selected
	dsa_use_fp8            bool   // true = NemoChonk DSA FP8 KV cache active
	mtp_subvocab           bool   // true = NemoChonk MTP dynamic subvocab active
	shortlist              bool   // true = NemoChonk MTP shortlist active
	fp8_active             bool   // true = NemoChonk MTP FP8 linear active
	loopcd_omega           f32    // loop-CD extrapolation weight (exact float bits in key)
	loopcd_ref             int    // loop-CD reference pass index
	loop_recur_gate        f32    // loop-CD recurrence gate (exact float bits in key)
	loop_cd_enabled        bool   // true = loop-CD active inside graph
	lm_head_screen         bool   // true = LM head screening active inside graph
	moe_conf_topk          bool   // true = MoE confidence top-k pruning active
	moe_conf_thresh        f32    // MoE confidence threshold (exact float bits in key)
	moe_budget_tokens      int    // >0 when MoE token budget cap active
	moe_budget_rows        int    // >0 actual cur_rows passed to moe_spec_budget_f32
	moe_budget_top_k       int    // >0 top_k passed to moe_spec_budget_f32
	moe_budget_root_stride int    // >0 root_stride passed to moe_spec_budget_f32
	aqua_active            bool   // true = Aqua attention/path active inside graph
	sgf_active             bool   // true = SGF gating/path active inside graph
	lora_id                string // active LoRA adapter identity (collision-free key)
}

pub fn (k GraphBucketKey) str_key() string {
	mut base := if k.rows > 0 {
		'${k.bucket_rows}:${k.max_seq_pages}:w${k.rows}'
	} else {
		'${k.bucket_rows}:${k.max_seq_pages}'
	}
	if k.bsz > 1 {
		base += ':b${k.bsz}'
	}
	if k.full_greedy {
		base += ':fg'
	}
	if k.staged_gdn {
		base += ':sg'
	}
	if k.use_qsa_topk {
		base += ':qsa'
	}
	if k.gdn_state_ef_enabled {
		base += ':ef'
	}
	if k.long_kv {
		base += ':lkv'
	}
	if k.photon_active {
		base += ':ph'
	}
	if k.slot_id > 0 { base += ':sl${k.slot_id}' }
	if k.rope_pos_active { base += ':rp' }
	if k.dflash_active { base += ':df' }
	if k.tree_verify { base += ':tv' }
	if k.gdn_state_int8 { base += ':gi8' }
	if k.gdn_state_f16 { base += ':gf16' }
	if k.gdn_fp8s { base += ':gfp8' }
	if k.hc_int8 { base += ':hci8' }
	if k.hc_int4 { base += ':hci4' }
	if k.sealkv_enabled { base += ':skv' }
	if k.lora_active { base += ':lora' }
	if k.verify_ckpt_active { base += ':vck' }
	if k.proj_keep_active { base += ':pk' }
	if k.deltalog_verify_active { base += ':dlv' }
	if k.loop_passes > 1 { base += ':lp${k.loop_passes}' }
	if k.kv_codec.len > 0 { base += ':kvc_${k.kv_codec}' }
	if k.gr_coop_enabled { base += ':grc' }
	if k.power_mode.len > 0 { base += ':pm_${k.power_mode}' }
	if k.dsa_use_fp8 { base += ':dfp8' }
	if k.mtp_subvocab { base += ':msv' }
	if k.shortlist { base += ':msl' }
	if k.fp8_active { base += ':fp8' }
	if k.loop_cd_enabled { base += ':lcd' }
	if math.f32_bits(k.loopcd_omega) != 0 { base += ':lo${math.f32_bits(k.loopcd_omega):x}' }
	if k.loopcd_ref != 0 { base += ':lr${k.loopcd_ref}' }
	if math.f32_bits(k.loop_recur_gate) != 0 { base += ':lrg${math.f32_bits(k.loop_recur_gate):x}' }
	if k.lm_head_screen { base += ':lhs' }
	if k.moe_conf_topk { base += ':mct' }
	if math.f32_bits(k.moe_conf_thresh) != 0 { base += ':mth${math.f32_bits(k.moe_conf_thresh):x}' }
	if k.moe_budget_tokens > 0 { base += ':mbt${k.moe_budget_tokens}' }
	if k.moe_budget_rows > 0 { base += ':mbr${k.moe_budget_rows}' }
	if k.moe_budget_top_k > 0 { base += ':mbk${k.moe_budget_top_k}' }
	if k.moe_budget_root_stride > 0 { base += ':mrs${k.moe_budget_root_stride}' }
	if k.aqua_active { base += ':aq' }
	if k.sgf_active { base += ':sgf' }
	if k.lora_id.len > 0 { base += ':lid_${k.lora_id}' }
	return base
}

pub fn (k GraphBucketKey) shape_key() string {
	mut base := if k.rows > 0 {
		'${k.bucket_rows}:${k.max_seq_pages}:w${k.rows}'
	} else {
		'${k.bucket_rows}:${k.max_seq_pages}'
	}
	if k.bsz > 1 {
		base += ':b${k.bsz}'
	}
	if k.full_greedy {
		base += ':fg'
	}
	if k.staged_gdn {
		base += ':sg'
	}
	if k.use_qsa_topk {
		base += ':qsa'
	}
	if k.gdn_state_ef_enabled {
		base += ':ef'
	}
	if k.long_kv {
		base += ':lkv'
	}
	if k.photon_active { base += ':ph' }
	if k.rope_pos_active { base += ':rp' }
	if k.dflash_active { base += ':df' }
	if k.tree_verify { base += ':tv' }
	if k.gdn_state_int8 { base += ':gi8' }
	if k.gdn_state_f16 { base += ':gf16' }
	if k.gdn_fp8s { base += ':gfp8' }
	if k.hc_int8 { base += ':hci8' }
	if k.hc_int4 { base += ':hci4' }
	if k.sealkv_enabled { base += ':skv' }
	if k.lora_active { base += ':lora' }
	if k.verify_ckpt_active { base += ':vck' }
	if k.proj_keep_active { base += ':pk' }
	if k.deltalog_verify_active { base += ':dlv' }
	if k.loop_passes > 1 { base += ':lp${k.loop_passes}' }
	if k.kv_codec.len > 0 { base += ':kvc_${k.kv_codec}' }
	if k.gr_coop_enabled { base += ':grc' }
	if k.power_mode.len > 0 { base += ':pm_${k.power_mode}' }
	if k.dsa_use_fp8 { base += ':dfp8' }
	if k.mtp_subvocab { base += ':msv' }
	if k.shortlist { base += ':msl' }
	if k.fp8_active { base += ':fp8' }
	if k.loop_cd_enabled { base += ':lcd' }
	if math.f32_bits(k.loopcd_omega) != 0 { base += ':lo${math.f32_bits(k.loopcd_omega):x}' }
	if k.loopcd_ref != 0 { base += ':lr${k.loopcd_ref}' }
	if math.f32_bits(k.loop_recur_gate) != 0 { base += ':lrg${math.f32_bits(k.loop_recur_gate):x}' }
	if k.lm_head_screen { base += ':lhs' }
	if k.moe_conf_topk { base += ':mct' }
	if math.f32_bits(k.moe_conf_thresh) != 0 { base += ':mth${math.f32_bits(k.moe_conf_thresh):x}' }
	if k.moe_budget_tokens > 0 { base += ':mbt${k.moe_budget_tokens}' }
	if k.moe_budget_rows > 0 { base += ':mbr${k.moe_budget_rows}' }
	if k.moe_budget_top_k > 0 { base += ':mbk${k.moe_budget_top_k}' }
	if k.moe_budget_root_stride > 0 { base += ':mrs${k.moe_budget_root_stride}' }
	if k.aqua_active { base += ':aq' }
	if k.sgf_active { base += ':sgf' }
	if k.lora_id.len > 0 { base += ':lid_${k.lora_id}' }
	return base
}

pub fn (k GraphBucketKey) moving_key() string {
	return 'sl${k.slot_id}'
}

pub struct GraphBucketEntry {
pub:
	key GraphBucketKey
pub mut:
	graph           Graph
	exec            GraphExec
	desc            EsGraphDesc
	captured        bool
	replay_count    u64
	last_used       u64
	host_seqlens    []i32
	host_table      []i32
	host_row_ids    []i32
	last_bt_hash    u64
	last_slot_hash  u64
	last_md_bsz     int
	last_bt_dst_ptr u64
	pin_held           bool
	pin_stream         Stream
	last_launch_stream Stream
}

pub struct GraphBucketRunner {
pub:
	buckets       []int
	max_seq_pages int
pub mut:
	max_cached_graphs     int = 48
	tier_ways             int = 4
	sighting_need         int = 2
	use_clock             u64
	entries               map[string]GraphBucketEntry
	retired_entries       []&GraphBucketEntry
	sightings             map[string]int
	capture_mu            &sync.Mutex = sync.new_mutex()
	capture_locked        bool
	active_capture_pin_held   bool
	active_capture_pin_stream Stream
	cooldown_until_ms     i64
	capture_fail_count    int
	graph_pool                  MemPool
	graph_pool_device           int
	graph_pool_ready            bool
	graph_guard_captured_keys   map[string]u64
	graph_guard_next_id         u64 = 1
	graph_guard_eager_fallbacks u64
	graph_guard_stream_rejects  u64
	cooldown_ms           i64 = 250
	aux_stream            Stream
	dma_stream            Stream
	exec_update_hits      u64
	exec_update_fallbacks u64
	tier_evictions        u64
	d_lane_slots          &i32 = unsafe { nil }
	lane_table_cap        int
	host_lane_slots       []i32
	last_key_valid        bool
	last_key              GraphBucketKey
	last_entry            &GraphBucketEntry = unsafe { nil }
	// Fixed flat lookup table for batch/bucket sizes [1..8] bypassing map hashing on decode.
	fast_bsz_valid [9]bool
	fast_bsz_key   [9]GraphBucketKey
	fast_bsz_entry [9]&GraphBucketEntry
}

pub fn new_graph_bucket_runner(buckets []int, max_seq_pages int) GraphBucketRunner {
	mut sorted := buckets.clone()
	sorted.sort()
	return GraphBucketRunner{
		buckets:                     sorted
		max_seq_pages:               max_seq_pages
		entries:                     map[string]GraphBucketEntry{}
		sightings:                   map[string]int{}
		graph_guard_captured_keys:   map[string]u64{}
		capture_mu:                  sync.new_mutex()
	}
}

const graph_runner_max_sightings = 1024

// should_capture gates graph capture behind a sighting threshold (default 2) so
// one-shot transient shapes do not pollute the graph cache.
pub fn (mut r GraphBucketRunner) should_capture(key GraphBucketKey) bool {
	sk := key.str_key()
	if e := r.entries[sk] {
		if e.captured {
			return false
		}
	}
	if sk !in r.sightings && r.sightings.len >= graph_runner_max_sightings {
		mut kept := map[string]int{}
		for k, v in r.sightings {
			if e := r.entries[k] {
				if e.captured {
					kept[k] = v
				}
			}
		}
		r.sightings = kept.move()
		if r.sightings.len >= graph_runner_max_sightings {
			r.sightings.clear()
		}
	}
	need := if (key.rows <= 16 && key.bsz <= 8) || (key.rows >= 16 && key.rows == key.bucket_rows) {
		1
	} else if r.sighting_need > 0 {
		r.sighting_need
	} else {
		1
	}
	cnt := (r.sightings[sk] or { 0 }) + 1
	r.sightings[sk] = cnt
	return cnt >= need
}

fn log_cuda_rc(op string, rc int) {
	if rc != 0 {
		eprintln('[cuda.graph] ${op} failed: rc=${rc}')
	}
}

fn graph_entry_pin_end(mut entry GraphBucketEntry) {
	$if cuda ? {
		if entry.pin_held {
			s := entry.pin_stream
			entry.pin_held = false
			entry.pin_stream = unsafe { nil }
			log_cuda_rc('stream_graph_pin_end(entry)', stream_graph_pin_end(s))
		}
	}
	_ = entry
}

fn (mut r GraphBucketRunner) release_active_capture_pin() {
	$if cuda ? {
		if r.active_capture_pin_held {
			s := r.active_capture_pin_stream
			r.active_capture_pin_held = false
			r.active_capture_pin_stream = unsafe { nil }
			log_cuda_rc('stream_graph_pin_end(capture)', stream_graph_pin_end(s))
		}
	}
}

fn entry_has_live_handles(entry &GraphBucketEntry) bool {
	return entry.exec != unsafe { nil } || entry.graph != unsafe { nil }
		|| entry.desc.d_cache_seqlens != unsafe { nil }
		|| entry.desc.d_block_table != unsafe { nil }
		|| entry.desc.d_row_ids != unsafe { nil }
		|| entry.pin_held
}

fn destroy_entry_handles(mut entry GraphBucketEntry) {
	$if cuda ? {
		if entry.exec != unsafe { nil } {
			C.cudaGraphExecDestroy(entry.exec)
			entry.exec = unsafe { nil }
		}
		if entry.graph != unsafe { nil } {
			C.cudaGraphDestroy(entry.graph)
			entry.graph = unsafe { nil }
		}
		graph_entry_pin_end(mut entry)
	} $else {
		entry.exec = unsafe { nil }
		entry.graph = unsafe { nil }
		entry.pin_held = false
		entry.pin_stream = unsafe { nil }
	}
	entry.last_launch_stream = unsafe { nil }
	if entry.desc.d_cache_seqlens != unsafe { nil } {
		free_device(entry.desc.d_cache_seqlens)
		entry.desc.d_cache_seqlens = unsafe { nil }
	}
	if entry.desc.d_block_table != unsafe { nil } {
		free_device(entry.desc.d_block_table)
		entry.desc.d_block_table = unsafe { nil }
	}
	if entry.desc.d_row_ids != unsafe { nil } {
		free_device(entry.desc.d_row_ids)
		entry.desc.d_row_ids = unsafe { nil }
	}
	entry.captured = false
}

fn (mut r GraphBucketRunner) retain_retired_entry(mut ev GraphBucketEntry) {
	ev.captured = false
	if !entry_has_live_handles(&ev) {
		return
	}
	r.retired_entries << &GraphBucketEntry{
		key:                ev.key
		graph:              ev.graph
		exec:               ev.exec
		desc:               ev.desc
		captured:           false
		replay_count:       ev.replay_count
		last_used:          ev.last_used
		pin_held:           ev.pin_held
		pin_stream:         ev.pin_stream
		last_launch_stream: ev.last_launch_stream
	}
	ev.graph = unsafe { nil }
	ev.exec = unsafe { nil }
	ev.desc.d_cache_seqlens = unsafe { nil }
	ev.desc.d_block_table = unsafe { nil }
	ev.desc.d_row_ids = unsafe { nil }
	ev.pin_held = false
	ev.pin_stream = unsafe { nil }
	ev.last_launch_stream = unsafe { nil }
}

fn (mut r GraphBucketRunner) drain_retired_entries(sync_ok bool) {
	if !sync_ok || r.retired_entries.len == 0 {
		return
	}
	for i := 0; i < r.retired_entries.len; i++ {
		mut ret := r.retired_entries[i]
		if ret != unsafe { nil } {
			destroy_entry_handles(mut ret)
		}
	}
	r.retired_entries.clear()
}

fn (mut r GraphBucketRunner) finalize_evicted_entry(mut ev GraphBucketEntry, sync_ok bool) {
	if !sync_ok {
		r.retain_retired_entry(mut ev)
	} else {
		destroy_entry_handles(mut ev)
		r.drain_retired_entries(true)
	}
	ev_key := ev.key.str_key()
	r.sightings.delete(ev_key)
	r.graph_guard_captured_keys.delete(ev_key)
	r.clear_fast_cache()
}

fn (mut r GraphBucketRunner) free_evicted_entry(mut ev GraphBucketEntry) {
	mut sync_ok := true
	$if cuda ? {
		rc_ad := r.sync_aux_and_dma_streams()
		if rc_ad != 0 {
			eprintln('[cuda.graph] WARN: free_evicted_entry aux/dma sync failed: rc=${rc_ad}; retaining live handles')
			sync_ok = false
		}
		if entry_has_live_handles(&ev) || r.retired_entries.len > 0 {
			rc_dev := C.cudaDeviceSynchronize()
			if rc_dev != 0 {
				log_cuda_rc('free_evicted_entry device sync', rc_dev)
				sync_ok = false
			}
		}
	}
	r.finalize_evicted_entry(mut ev, sync_ok)
}

// evict_shape_tier_if_full enforces a 2-tier (shape, moving) N-way LRU (default 4 ways
// per shape_key) so moving variants cannot crowd out other shapes.
fn (mut r GraphBucketRunner) evict_shape_tier_if_full(key &GraphBucketKey) {
	ways := if r.tier_ways > 0 { r.tier_ways } else { 4 }
	target_shape := key.shape_key()
	exclude_key := key.str_key()
	for {
		mut shape_n := 0
		mut oldest_k := ''
		mut oldest_ts := u64(0xFFFFFFFFFFFFFFFF)
		for k, e in r.entries {
			if k == exclude_key || !e.captured {
				continue
			}
			if e.key.shape_key() != target_shape {
				continue
			}
			shape_n++
			if e.last_used < oldest_ts {
				oldest_ts = e.last_used
				oldest_k = k
			}
		}
		if shape_n < ways || oldest_k.len == 0 {
			break
		}
		mut ev := r.entries[oldest_k] or { break }
		r.free_evicted_entry(mut ev)
		r.entries.delete(oldest_k)
		r.tier_evictions++
	}
}

pub fn (mut r GraphBucketRunner) attach_streams(sp StreamPair) {
	r.aux_stream = sp.aux
	r.dma_stream = sp.dma
}

pub fn (r &GraphBucketRunner) select_bucket(active_rows int) int {
	if active_rows <= 0 {
		return 0
	}
	for b in r.buckets {
		if b >= active_rows {
			return b
		}
	}
	return 0
}

@[inline]
fn fast_bsz_slot(key &GraphBucketKey) int {
	if key.bsz >= 1 && key.bsz <= 8 {
		return key.bsz
	}
	if key.bsz == 0 && key.bucket_rows >= 1 && key.bucket_rows <= 8 {
		return key.bucket_rows
	}
	return -1
}

fn (mut r GraphBucketRunner) clear_fast_cache() {
	r.last_key_valid = false
	r.last_entry = unsafe { nil }
	for i := 0; i < 9; i++ {
		r.fast_bsz_valid[i] = false
		r.fast_bsz_entry[i] = unsafe { nil }
	}
}

pub fn (mut r GraphBucketRunner) get_or_alloc(key GraphBucketKey) !&GraphBucketEntry {
	slot := fast_bsz_slot(&key)
	if slot >= 1 && r.fast_bsz_valid[slot] && r.fast_bsz_key[slot] == key
		&& r.fast_bsz_entry[slot] != unsafe { nil } {
		return r.fast_bsz_entry[slot]
	}
	if r.last_key_valid && r.last_key == key && r.last_entry != unsafe { nil } {
		if slot >= 1 {
			r.fast_bsz_valid[slot] = true
			r.fast_bsz_key[slot] = key
			r.fast_bsz_entry[slot] = r.last_entry
		}
		return r.last_entry
	}
	sk := key.str_key()
	if sk !in r.entries {
		mut d_seqlens := &i32(unsafe { nil })
		mut d_table := &i32(unsafe { nil })
		mut d_rows := &i32(unsafe { nil })
		if is_cuda_enabled() && key.bucket_rows > 0 && key.max_seq_pages > 0 {
			new_seqlens := malloc_device(u64(key.bucket_rows) * 4)!
			new_table := malloc_device(u64(key.bucket_rows) * u64(key.max_seq_pages) * 4) or {
				free_device(new_seqlens)
				return err
			}
			new_rows := malloc_device(u64(key.bucket_rows) * 4) or {
				free_device(new_table)
				free_device(new_seqlens)
				return err
			}
			d_seqlens = unsafe { &i32(new_seqlens) }
			d_table = unsafe { &i32(new_table) }
			d_rows = unsafe { &i32(new_rows) }
		}
		// Inserting into r.entries may rehash existing value buckets; invalidate cached pointers.
		r.clear_fast_cache()
		r.entries[sk] = GraphBucketEntry{
			key:          key
			desc:         EsGraphDesc{
				active_rows:     0
				bucket_rows:     i32(key.bucket_rows)
				max_seq_pages:   i32(key.max_seq_pages)
				extra_tokens:    1
				d_cache_seqlens: d_seqlens
				d_block_table:   d_table
				d_row_ids:       d_rows
			}
			host_seqlens: []i32{len: key.bucket_rows}
			host_table:   []i32{len: key.bucket_rows * key.max_seq_pages}
			host_row_ids: []i32{len: key.bucket_rows}
		}
	}
	entry := unsafe { &r.entries[sk] }
	r.last_key_valid = true
	r.last_key = key
	r.last_entry = entry
	if slot >= 1 {
		r.fast_bsz_valid[slot] = true
		r.fast_bsz_key[slot] = key
		r.fast_bsz_entry[slot] = entry
	}
	return entry
}

fn (mut r GraphBucketRunner) evict_lru_if_full(exclude_key string) {
	if r.max_cached_graphs <= 0 {
		return
	}
	for {
		mut captured_n := 0
		mut oldest_k := ''
		mut oldest_ts := u64(0xFFFFFFFFFFFFFFFF)
		for k, e in r.entries {
			if k == exclude_key || !e.captured {
				continue
			}
			captured_n++
			if e.last_used < oldest_ts {
				oldest_ts = e.last_used
				oldest_k = k
			}
		}
		if captured_n < r.max_cached_graphs || oldest_k.len == 0 {
			break
		}
		mut ev := r.entries[oldest_k] or { break }
		r.free_evicted_entry(mut ev)
		r.entries.delete(oldest_k)
	}
}

fn (mut r GraphBucketRunner) evict_lru_half(keep_key &GraphBucketKey) int {
	keep := keep_key.str_key()
	mut keys := []string{}
	mut times := []u64{}
	for k, e in r.entries {
		if k == keep || !e.captured {
			continue
		}
		keys << k
		times << e.last_used
	}
	if keys.len == 0 {
		return 0
	}
	// Sort ascending by last_used so oldest graphs are evicted first.
	for i := 0; i < keys.len; i++ {
		mut min_idx := i
		for j := i + 1; j < keys.len; j++ {
			if times[j] < times[min_idx] {
				min_idx = j
			}
		}
		if min_idx != i {
			tk := keys[i]
			keys[i] = keys[min_idx]
			keys[min_idx] = tk
			tt := times[i]
			times[i] = times[min_idx]
			times[min_idx] = tt
		}
	}
	mut to_evict := keys.len / 2
	if to_evict < 1 {
		to_evict = 1
	}
	mut evicted := 0
	for i := 0; i < to_evict; i++ {
		k := keys[i]
		mut ev := r.entries[k] or { continue }
		r.free_evicted_entry(mut ev)
		r.entries.delete(k)
		evicted++
	}
	return evicted
}

fn (mut r GraphBucketRunner) tighten_cap_and_cooldown() {
	if r.max_cached_graphs > 4 {
		next_cap := r.max_cached_graphs * 3 / 4
		r.max_cached_graphs = if next_cap >= 4 { next_cap } else { 4 }
	}
	r.capture_fail_count++
	cd := if r.cooldown_ms > 0 { r.cooldown_ms } else { i64(250) }
	r.cooldown_until_ms = time.now().unix_milli() + cd
}

fn (mut r GraphBucketRunner) sync_aux_and_dma_streams() int {
	mut first_rc := 0
	$if cuda ? {
		if r.aux_stream != unsafe { nil } {
			rc := C.cudaStreamSynchronize(r.aux_stream)
			if rc != 0 {
				log_cuda_rc('aux_stream sync', rc)
				first_rc = rc
			}
		}
		if r.dma_stream != unsafe { nil } {
			rc := C.cudaStreamSynchronize(r.dma_stream)
			if rc != 0 {
				log_cuda_rc('dma_stream sync', rc)
				if first_rc == 0 {
					first_rc = rc
				}
			}
		}
	}
	return first_rc
}

// lock_capture lazily initializes capture_mu if nil and acquires it.
pub fn (mut r GraphBucketRunner) lock_capture() {
	if r.capture_mu == unsafe { nil } {
		r.capture_mu = sync.new_mutex()
	}
	r.capture_mu.lock()
}

// Lock order: capture_mu protects r.entries and capture state. Initial stream
// drains run outside capture_mu; only a concurrent last_launch_stream change
// triggers a bounded re-sync under capture_mu (no host callbacks may re-enter
// begin_capture on compute/aux/dma streams).
pub fn (mut r GraphBucketRunner) begin_capture(key GraphBucketKey, stream Stream) ! {
	sk := key.str_key()
	r.lock_capture()
	if r.cooldown_until_ms > 0 && time.now().unix_milli() < r.cooldown_until_ms {
		r.capture_mu.unlock()
		return error('cudaStreamBeginCapture(${sk}) deferred during self-heal cooldown')
	}
	aux_s := r.aux_stream
	dma_s := r.dma_stream
	mut prev_launch_s := Stream(unsafe { nil })
	if existing := r.entries[sk] {
		if existing.graph != unsafe { nil } || existing.exec != unsafe { nil } {
			prev_launch_s = existing.last_launch_stream
		}
	}
	r.capture_mu.unlock()

	$if cuda ? {
		if aux_s != unsafe { nil } {
			rc_aux := C.cudaStreamSynchronize(aux_s)
			if rc_aux != 0 {
				log_cuda_rc('begin_capture(${sk}) aux_stream sync', rc_aux)
				return error('begin_capture(${sk}) aux_stream sync failed: rc=${rc_aux}')
			}
		}
		if dma_s != unsafe { nil } {
			rc_dma := C.cudaStreamSynchronize(dma_s)
			if rc_dma != 0 {
				log_cuda_rc('begin_capture(${sk}) dma_stream sync', rc_dma)
				return error('begin_capture(${sk}) dma_stream sync failed: rc=${rc_dma}')
			}
		}
		if prev_launch_s != unsafe { nil } {
			rc_prev := C.cudaStreamSynchronize(prev_launch_s)
			if rc_prev != 0 {
				log_cuda_rc('begin_capture(${sk}) stream sync', rc_prev)
				return error('begin_capture(${sk}) stream sync failed: rc=${rc_prev}')
			}
		}
		if stream != unsafe { nil } && stream != prev_launch_s {
			rc_cur := C.cudaStreamSynchronize(stream)
			if rc_cur != 0 {
				log_cuda_rc('begin_capture(${sk}) cur stream sync', rc_cur)
				return error('begin_capture(${sk}) cur stream sync failed: rc=${rc_cur}')
			}
		}
	}

	r.capture_mu.lock()
	if r.cooldown_until_ms > 0 && time.now().unix_milli() < r.cooldown_until_ms {
		r.capture_mu.unlock()
		return error('cudaStreamBeginCapture(${sk}) deferred during self-heal cooldown')
	}
	r.evict_shape_tier_if_full(&key)
	r.evict_lru_if_full(sk)
	mut entry := r.get_or_alloc(key) or {
		r.capture_mu.unlock()
		return err
	}
	// Preserve entry.exec across recapture so end_capture_and_instantiate can
	// attempt an in-place cudaGraphExecUpdate before falling back to destroy+instantiate.
	if entry.graph != unsafe { nil } || entry.exec != unsafe { nil } {
		$if cuda ? {
			cur_prev := entry.last_launch_stream
			if cur_prev != prev_launch_s && cur_prev != unsafe { nil } {
				rc_re := C.cudaStreamSynchronize(cur_prev)
				if rc_re != 0 {
					log_cuda_rc('begin_capture(${sk}) re-sync stream', rc_re)
					r.capture_mu.unlock()
					return error('begin_capture(${sk}) re-sync stream failed: rc=${rc_re}')
				}
			}
			if entry.graph != unsafe { nil } {
				C.cudaGraphDestroy(entry.graph)
			}
		}
		entry.graph = unsafe { nil }
		if entry.exec == unsafe { nil } {
			entry.last_launch_stream = unsafe { nil }
			graph_entry_pin_end(mut entry)
		}
	}
	$if cuda ? {
		rc_pin := stream_graph_pin_begin(stream)
		if rc_pin == 0 {
			r.active_capture_pin_held = true
			r.active_capture_pin_stream = stream
		} else {
			log_cuda_rc('begin_capture(${key.str_key()}) pin_begin', rc_pin)
		}
		rc := C.cudaStreamBeginCapture(stream, cuda_stream_capture_mode_relaxed)
		if rc != 0 {
			r.release_active_capture_pin()
			last_err := C.cudaGetLastError()
			if last_err != 0 && last_err != rc {
				eprintln('[cuda.graph] begin_capture(${key.str_key()}) cleared sticky error: rc=${last_err}')
			}
			if rc == cuda_err_memory_allocation || rc == cuda_err_not_permitted {
				evicted := r.evict_lru_half(&key)
				eprintln('[cuda.graph] begin_capture(${key.str_key()}) OOM/not-permitted rc=${rc}; evicted=${evicted} graphs')
				r.tighten_cap_and_cooldown()
			}
			r.capture_mu.unlock()
			return error('cudaStreamBeginCapture(${key.str_key()}) failed: rc=${rc}')
		}
	}
	_ = stream
	entry.captured = false
	r.capture_locked = true
}

pub fn (mut r GraphBucketRunner) evict_other_graphs(keep_key GraphBucketKey) int {
	keep := keep_key.str_key()
	mut to_evict := []string{}
	for k, e in r.entries {
		if k == keep {
			continue
		}
		if !e.captured && e.exec == unsafe { nil } && e.graph == unsafe { nil } {
			continue
		}
		to_evict << k
	}
	mut evicted := 0
	for k in to_evict {
		mut e := r.entries[k] or { continue }
		r.free_evicted_entry(mut e)
		r.entries.delete(k)
		evicted++
	}
	return evicted
}

pub fn (mut r GraphBucketRunner) end_capture_and_instantiate(key GraphBucketKey, stream Stream) ! {
	defer {
		r.release_active_capture_pin()
		if r.capture_locked && r.capture_mu != unsafe { nil } {
			r.capture_locked = false
			r.capture_mu.unlock()
		}
	}
	mut entry := r.get_or_alloc(key)!
	$if cuda ? {
		mut gr := voidptr(unsafe { nil })
		rc_end := C.cudaStreamEndCapture(stream, unsafe { voidptr(&gr) })
		if rc_end != 0 {
			if gr != unsafe { nil } {
				log_cuda_rc('end_capture(${key.str_key()}) fail stream sync', C.cudaStreamSynchronize(stream))
				C.cudaGraphDestroy(gr)
			}
			last_err := C.cudaGetLastError()
			if last_err != 0 && last_err != rc_end {
				eprintln('[cuda.graph] end_capture(${key.str_key()}) cleared sticky error: rc=${last_err}')
			}
			if rc_end == cuda_err_memory_allocation || rc_end == cuda_err_not_permitted {
				evicted := r.evict_lru_half(&key)
				eprintln('[cuda.graph] end_capture(${key.str_key()}) OOM/not-permitted rc=${rc_end}; evicted=${evicted} graphs')
				r.tighten_cap_and_cooldown()
			}
			return error('cudaStreamEndCapture(${key.str_key()}) failed: rc=${rc_end}')
		}
		mut updated_in_place := false
		if entry.exec != unsafe { nil } {
			mut upd_info := [8]u64{}
			rc_upd := C.cudaGraphExecUpdate(entry.exec, gr, voidptr(&upd_info[0]))
			if rc_upd == 0 {
				updated_in_place = true
				r.exec_update_hits++
				entry.graph = gr
				log_cuda_rc('graph_upload(${key.str_key()}.update)', graph_upload(entry.exec, stream))
			} else {
				upd_last := C.cudaGetLastError()
				if upd_last != 0 && upd_last != rc_upd {
					eprintln('[cuda.graph] exec_update(${key.str_key()}) cleared sticky error: rc=${upd_last}')
				}
				r.exec_update_fallbacks++
				// Lock order: capture_mu is held from begin_capture through end_capture;
				// drain sync_s/stream before destroying entry.exec (no host callbacks may
				// re-enter capture_mu). Fail closed without destroying entry.exec on error.
				sync_s := if entry.last_launch_stream != unsafe { nil } {
					entry.last_launch_stream
				} else {
					stream
				}
				rc_s1 := C.cudaStreamSynchronize(sync_s)
				log_cuda_rc('exec_update(${key.str_key()}) fallback stream sync', rc_s1)
				mut rc_s2 := 0
				if sync_s != stream && stream != unsafe { nil } {
					rc_s2 = C.cudaStreamSynchronize(stream)
					log_cuda_rc('exec_update(${key.str_key()}) cur stream sync', rc_s2)
				}
				upd_sync_err := C.cudaGetLastError()
				if upd_sync_err != 0 {
					eprintln('[cuda.graph] exec_update(${key.str_key()}) cleared post-sync error: rc=${upd_sync_err}')
				}
				if rc_s1 != 0 || rc_s2 != 0 {
					C.cudaGraphDestroy(gr)
					fail_rc := if rc_s1 != 0 { rc_s1 } else { rc_s2 }
					return error('exec_update(${key.str_key()}) fallback stream sync failed: rc=${fail_rc}')
				}
				C.cudaGraphExecDestroy(entry.exec)
				entry.exec = unsafe { nil }
				entry.last_launch_stream = unsafe { nil }
			}
		}
		if !updated_in_place {
			mut ex := voidptr(unsafe { nil })
			mut rc_inst := C.cudaGraphInstantiate(unsafe { voidptr(&ex) }, gr, 0)
			if rc_inst == cuda_err_memory_allocation || rc_inst == cuda_err_not_permitted {
				// Self-heal on OOM/not-permitted: evict half LRU, tighten cap, retry once.
				inst_last := C.cudaGetLastError()
				if inst_last != 0 && inst_last != rc_inst {
					eprintln('[cuda.graph] instantiate(${key.str_key()}) cleared sticky error: rc=${inst_last}')
				}
				evicted := r.evict_lru_half(&key)
				if r.max_cached_graphs > 4 {
					next_cap := r.max_cached_graphs * 3 / 4
					r.max_cached_graphs = if next_cap >= 4 { next_cap } else { 4 }
				}
				if evicted > 0 {
					ex = unsafe { nil }
					rc_inst = C.cudaGraphInstantiate(unsafe { voidptr(&ex) }, gr, 0)
				}
				if rc_inst != 0 { r.tighten_cap_and_cooldown() }
			}
			if rc_inst != 0 {
				inst_err := C.cudaGetLastError()
				if inst_err != 0 && inst_err != rc_inst {
					eprintln('[cuda.graph] instantiate_fail(${key.str_key()}) cleared sticky error: rc=${inst_err}')
				}
				C.cudaGraphDestroy(gr)
				entry.captured = false
				if entry.exec == unsafe { nil } {
					entry.last_launch_stream = unsafe { nil }
					graph_entry_pin_end(mut entry)
				}
				return error('cudaGraphInstantiate(${key.str_key()}) failed: rc=${rc_inst}')
			}
			entry.graph = gr
			entry.exec = ex
			log_cuda_rc('graph_upload(${key.str_key()}.instantiate)', graph_upload(ex, stream))
		}
		// Transfer the in-flight capture pin onto entry, releasing any prior pin.
		graph_entry_pin_end(mut entry)
		if r.active_capture_pin_held {
			entry.pin_held = true
			entry.pin_stream = r.active_capture_pin_stream
			r.active_capture_pin_held = false
			r.active_capture_pin_stream = unsafe { nil }
		}
	}
	_ = stream
	r.capture_fail_count = 0
	r.cooldown_until_ms = 0
	r.use_clock++
	entry.last_used = r.use_clock
	entry.captured = true
}

// update_or_instantiate_cpu exercises the in-place exec update vs fallback
// state machine on CPU builds for deterministic verification.
pub fn (mut r GraphBucketRunner) update_or_instantiate_cpu(key GraphBucketKey, update_succeeds bool) !bool {
	r.evict_shape_tier_if_full(&key)
	r.evict_lru_if_full(key.str_key())
	mut entry := r.get_or_alloc(key)!
	mut updated := false
	if entry.captured {
		if update_succeeds {
			r.exec_update_hits++
			updated = true
		} else {
			r.exec_update_fallbacks++
			updated = false
		}
	}
	r.use_clock++
	entry.last_used = r.use_clock
	entry.captured = true
	return updated
}

pub fn (mut r GraphBucketRunner) abort_capture(stream Stream) {
	defer {
		r.release_active_capture_pin()
		if r.capture_locked && r.capture_mu != unsafe { nil } {
			r.capture_locked = false
			r.capture_mu.unlock()
		}
	}
	$if cuda ? {
		mut gr := voidptr(unsafe { nil })
		rc_end := C.cudaStreamEndCapture(stream, unsafe { voidptr(&gr) })
		if rc_end != 0 {
			eprintln('[cuda.graph] abort_capture end_capture rc=${rc_end}')
		}
		last_err := C.cudaGetLastError()
		if last_err != 0 && last_err != rc_end {
			eprintln('[cuda.graph] abort_capture cleared sticky error: rc=${last_err}')
		}
		if gr != unsafe { nil } {
			C.cudaGraphDestroy(gr)
		}
	}
	_ = stream
}

pub fn (mut r GraphBucketRunner) launch_entry(mut entry GraphBucketEntry, key GraphBucketKey, active_rows int, extra_tokens int, sp &StreamPair) !bool {
	if r.aux_stream == unsafe { nil } && sp.aux != unsafe { nil } {
		r.aux_stream = sp.aux
	}
	if r.dma_stream == unsafe { nil } && sp.dma != unsafe { nil } {
		r.dma_stream = sp.dma
	}
	if active_rows > key.bucket_rows {
		return error('active_rows ${active_rows} exceeds bucket ${key.bucket_rows}')
	}
	entry.desc.active_rows = i32(active_rows)
	entry.desc.extra_tokens = i32(extra_tokens)
	if !entry.captured {
		return false
	}
	$if cuda ? {
		if entry.exec != unsafe { nil } {
			rc := C.cudaGraphLaunch(entry.exec, sp.compute)
			if rc != 0 {
				return error('cudaGraphLaunch(${key.str_key()}) failed: rc=${rc}')
			}
			entry.last_launch_stream = sp.compute
		}
	}
	r.use_clock++
	entry.last_used = r.use_clock
	entry.replay_count++
	return true
}

pub fn (mut r GraphBucketRunner) invalidate_captured() {
	mut sync_ok := true
	rc_ad := r.sync_aux_and_dma_streams()
	if rc_ad != 0 {
		eprintln('[cuda.graph] WARN: invalidate_captured aux/dma sync failed: rc=${rc_ad}; retaining live graph handles')
		sync_ok = false
	}
	$if cuda ? {
		mut needs_sync := r.retired_entries.len > 0
		if !needs_sync {
			for _, entry in r.entries {
				if entry.exec != unsafe { nil } || entry.graph != unsafe { nil } {
					needs_sync = true
					break
				}
			}
		}
		if needs_sync {
			rc_dev := C.cudaDeviceSynchronize()
			if rc_dev != 0 {
				log_cuda_rc('invalidate_captured device sync', rc_dev)
				sync_ok = false
			}
		}
	}
	for _, mut entry in r.entries {
		if sync_ok {
			$if cuda ? {
				if entry.exec != unsafe { nil } {
					C.cudaGraphExecDestroy(entry.exec)
					entry.exec = unsafe { nil }
				}
				if entry.graph != unsafe { nil } {
					C.cudaGraphDestroy(entry.graph)
					entry.graph = unsafe { nil }
				}
				graph_entry_pin_end(mut entry)
			}
			entry.last_launch_stream = unsafe { nil }
		}
		entry.captured = false
	}
	r.drain_retired_entries(sync_ok)
	r.sightings.clear()
	r.graph_guard_captured_keys.clear()
	r.graph_guard_next_id = 1
	r.clear_fast_cache()
}

pub fn (mut r GraphBucketRunner) destroy() {
	mut sync_ok := true
	rc_ad := r.sync_aux_and_dma_streams()
	if rc_ad != 0 {
		eprintln('[cuda.graph] WARN: destroy aux/dma sync failed: rc=${rc_ad}; retaining live device buffers')
		sync_ok = false
	}
	$if cuda ? {
		mut needs_sync := r.d_lane_slots != unsafe { nil } || r.retired_entries.len > 0
		if !needs_sync {
			for _, entry in r.entries {
				if entry_has_live_handles(&entry) {
					needs_sync = true
					break
				}
			}
		}
		if needs_sync {
			rc_dev := C.cudaDeviceSynchronize()
			if rc_dev != 0 {
				log_cuda_rc('destroy device sync', rc_dev)
				sync_ok = false
			}
		}
	}
	for _, mut entry in r.entries {
		if sync_ok {
			destroy_entry_handles(mut entry)
		}
		entry.captured = false
	}
	if sync_ok {
		r.drain_retired_entries(true)
		r.release_active_capture_pin()
		r.entries.clear()
	}
	r.sightings.clear()
	r.graph_guard_captured_keys.clear()
	r.graph_guard_next_id = 1
	// graph_pool is a borrowed device-default mempool owned by the CUDA runtime;
	// never destroy or trim it here, only drop our reference.
	r.graph_pool = unsafe { nil }
	r.graph_pool_device = 0
	r.graph_pool_ready = false
	r.clear_fast_cache()
	if sync_ok && r.d_lane_slots != unsafe { nil } {
		free_device(r.d_lane_slots)
		r.d_lane_slots = unsafe { nil }
		r.lane_table_cap = 0
	}
	r.host_lane_slots.clear()
}
