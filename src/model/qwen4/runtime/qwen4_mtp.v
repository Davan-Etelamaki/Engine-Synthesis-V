module runtime

import cuda
import math
import model.qwen4.infra

// MtpWindow tracks a sliding local KV anchor for the MTP draft head so
// long-context prompts (32K-256K+) re-anchor cleanly onto the most recent
// max_ctx/2 window instead of overflowing or disabling drafting.
pub struct MtpWindow {
pub:
	max_ctx int = 32768
pub mut:
	pos_base       int
	reanchor_count u64
}

pub fn new_mtp_window(max_ctx int) MtpWindow {
	if max_ctx <= 0 {
		panic('new_mtp_window: invalid max_ctx=${max_ctx} (must be > 0)')
	}
	return MtpWindow{
		max_ctx: max_ctx
	}
}

pub fn (mut w MtpWindow) reanchor_for_prompt(cur_kv_len int, needed_steps int) (int, bool) {
	if w.max_ctx <= 0 {
		rel := if cur_kv_len >= w.pos_base { cur_kv_len - w.pos_base } else { 0 }
		return rel, false
	}
	steps := if needed_steps > 0 { needed_steps } else { 1 }
	cur_rel := cur_kv_len - w.pos_base
	if cur_rel + steps >= w.max_ctx {
		keep := if w.max_ctx / 2 > 0 { w.max_ctx / 2 } else { 1 }
		mut new_base := cur_kv_len - keep
		if new_base < 0 {
			new_base = 0
		}
		if steps < w.max_ctx {
			min_base := cur_kv_len + steps - (w.max_ctx - 1)
			if min_base > new_base {
				new_base = min_base
			}
		}
		w.pos_base = new_base
		w.reanchor_count++
		return w.local_kv_pos(cur_kv_len), true
	}
	mut rel := cur_rel
	if rel < 0 {
		rel = 0
	}
	return rel, false
}

pub fn (w &MtpWindow) local_kv_pos(abs_kv_pos int) int {
	mut rel := abs_kv_pos - w.pos_base
	if rel < 0 {
		rel = 0
	}
	if w.max_ctx > 0 && rel >= w.max_ctx {
		rel = w.max_ctx - 1
	}
	return rel
}

pub struct MtpHotBlocksCache {
pub mut:
	initialized             bool
	vocab_size              int
	eos_token_id            int
	d_hot_blocks            &u16 = unsafe { nil }
	num_hot                 int
	d_block_proto           voidptr
	d_pinned_blocks         &u16 = unsafe { nil }
	num_pinned              int
	d_dyn_hot_blocks        &u16 = unsafe { nil }
	cached_shortlist_blocks int
	lm_head_w               voidptr
	step_graph_warmed       bool
}

pub struct MtpPopPinnedSlot {
pub mut:
	ptr voidptr
	cap u64
}

pub struct MtpPopPinnedPool {
pub mut:
	slots [2]MtpPopPinnedSlot
	next  int
}

// Build and cache the device u16 block shortlist for MTP lm_head argmax.
// Each block covers 128 contiguous vocab IDs. Defaults to 0 (full vocab scan)
// because Qwen4's 248k vocab spreads common English/code tokens across the full
// range (including >32k and >151k). Set EXL3_MTP_HOT_BLOCKS=<N> to opt into a
// prefix shortlist plus special-token blocks.
@[unsafe]
pub fn (mut rt Qwen4MtpRuntime) ensure_mtp_hot_blocks(vocab_size int) (&u16, int) {
	mut m := rt.arenas
	if !cuda.is_cuda_enabled() || vocab_size <= 0 || (vocab_size & 127) != 0 {
		return unsafe { &u16(nil) }, 0
	}
	total_blocks := vocab_size >> 7
	eos_id := m.manifest.cfg.eos_token_id
	mut cache := &rt.hot_cache
	if cache.initialized && cache.vocab_size == vocab_size && cache.eos_token_id == eos_id {
		return cache.d_hot_blocks, cache.num_hot
	}
	if cache.d_hot_blocks != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(voidptr(cache.d_hot_blocks))
		cache.d_hot_blocks = unsafe { nil }
		cache.num_hot = 0
	}
	cache.initialized = true
	cache.vocab_size = vocab_size
	cache.eos_token_id = eos_id

	base_blocks := rt.hot_blocks_cfg
	if base_blocks <= 0 || base_blocks >= total_blocks {
		return unsafe { &u16(nil) }, 0
	}

	mut seen := []bool{len: total_blocks, init: false}
	mut blocks := []u16{cap: base_blocks + 8}
	for b := 0; b < base_blocks && b < total_blocks; b++ {
		seen[b] = true
		blocks << u16(b)
	}
	// Always include configured EOS token block.
	if eos_id >= 0 {
		eb := eos_id >> 7
		if eb < total_blocks && !seen[eb] {
			seen[eb] = true
			blocks << u16(eb)
		}
	}
	// Include Qwen2/3 special-token blocks (151552..151807: <|endoftext|>, <|im_start|>, <|im_end|>, <think>, </think>, <tool_call>).
	for b in [1184, 1185] {
		if b < total_blocks && !seen[b] {
			seen[b] = true
			blocks << u16(b)
		}
	}
	// Include Qwen4 special-token tail blocks (247936..vocab_size-1: eos=248044, <|im_start|>, <|im_end|>, <think>, </think>, <tool_call>).
	tail_start := if 1937 < total_blocks {
		1937
	} else if total_blocks >= 3 {
		total_blocks - 3
	} else {
		0
	}
	for b := tail_start; b < total_blocks; b++ {
		if !seen[b] {
			seen[b] = true
			blocks << u16(b)
		}
	}
	if blocks.len == 0 || blocks.len >= total_blocks {
		return unsafe { &u16(nil) }, 0
	}

	bytes := u64(blocks.len) * 2
	dev_ptr := cuda.malloc_device(bytes) or {
		return unsafe { &u16(nil) }, 0
	}
	rc := m.streams.dma_h2d_sync(dev_ptr, blocks.data, bytes)
	if rc != 0 {
		cuda.free_device(dev_ptr)
		return unsafe { &u16(nil) }, 0
	}
	cache.d_hot_blocks = unsafe { &u16(dev_ptr) }
	cache.num_hot = blocks.len
	println('[mtp] lm_head hot_blocks=${blocks.len}/${total_blocks} (base=${base_blocks}, eos=${eos_id})')
	return cache.d_hot_blocks, cache.num_hot
}

@[unsafe]
pub fn (mut rt Qwen4MtpRuntime) ensure_mtp_dynamic_shortlist(hidden_dim int, vocab_size int) (&u16, int, bool) {
	mut m := rt.arenas
	if !cuda.is_cuda_enabled() || vocab_size <= 0 || (vocab_size & 127) != 0 || hidden_dim <= 0
		|| !m.act.lm_head_exl3 || m.act.lm_head_w == unsafe { nil } {
		return unsafe { &u16(nil) }, 0, false
	}
	total_blocks := vocab_size >> 7
	req_blocks := m.cfg.mtp_shortlist_blocks
	mut cache := &rt.hot_cache
	if req_blocks != cache.cached_shortlist_blocks {
		if m.mtp_head.step_graph != unsafe { nil } || m.mtp_head.step_exec != unsafe { nil }
			|| m.mtp_head.step_graph_pin_held {
			cuda.stream_synchronize(m.streams.compute)
			destroy_mtp_step_graph(mut m.mtp_head)
			cache.step_graph_warmed = false
		}
		cache.cached_shortlist_blocks = req_blocks
	}
	if req_blocks <= 0 || req_blocks >= total_blocks {
		return unsafe { &u16(nil) }, 0, false
	}
	if cache.d_block_proto == unsafe { nil } || cache.lm_head_w != m.act.lm_head_w
		|| cache.vocab_size != vocab_size {
		if cache.d_block_proto != unsafe { nil } || cache.d_pinned_blocks != unsafe { nil }
			|| cache.d_dyn_hot_blocks != unsafe { nil } {
			cuda.stream_synchronize(m.streams.compute)
			m.graph_runner.invalidate_captured()
		}
		if cache.d_block_proto != unsafe { nil } {
			cuda.free_device(cache.d_block_proto)
			cache.d_block_proto = unsafe { nil }
		}
		if cache.d_pinned_blocks != unsafe { nil } {
			cuda.free_device(voidptr(cache.d_pinned_blocks))
			cache.d_pinned_blocks = unsafe { nil }
			cache.num_pinned = 0
		}
		if cache.d_dyn_hot_blocks != unsafe { nil } {
			cuda.free_device(voidptr(cache.d_dyn_hot_blocks))
			cache.d_dyn_hot_blocks = unsafe { nil }
		}
		proto_bytes := u64(total_blocks) * u64(hidden_dim) * 2
		proto_ptr := cuda.malloc_device(proto_bytes) or {
			return unsafe { &u16(nil) }, 0, false
		}
		rc_bp := cuda.mtp_build_block_prototypes_exl3_f16(m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh,
			proto_ptr, i32(hidden_dim), i32(vocab_size),
			i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb), m.streams.compute)
		if rc_bp != 0 {
			cuda.free_device(proto_ptr)
			return unsafe { &u16(nil) }, 0, false
		}
		dyn_ptr := cuda.malloc_device(u64(total_blocks) * 2) or {
			cuda.free_device(proto_ptr)
			return unsafe { &u16(nil) }, 0, false
		}
		// Build pinned blocks: common prefix (0..8), EOS, Qwen2/3 special, and Qwen4 tail special blocks.
		eos_id := m.manifest.cfg.eos_token_id
		mut seen := []bool{len: total_blocks, init: false}
		mut pinned := []u16{cap: 24}
		common_n := if total_blocks < 8 { total_blocks } else { 8 }
		for b := 0; b < common_n; b++ {
			seen[b] = true
			pinned << u16(b)
		}
		if eos_id >= 0 {
			eb := eos_id >> 7
			if eb < total_blocks && !seen[eb] {
				seen[eb] = true
				pinned << u16(eb)
			}
		}
		for b in [1184, 1185] {
			if b < total_blocks && !seen[b] {
				seen[b] = true
				pinned << u16(b)
			}
		}
		tail_start := if 1937 < total_blocks {
			1937
		} else if total_blocks >= 3 {
			total_blocks - 3
		} else {
			0
		}
		for b := tail_start; b < total_blocks; b++ {
			if !seen[b] {
				seen[b] = true
				pinned << u16(b)
			}
		}
		if pinned.len > 0 {
			pin_bytes := u64(pinned.len) * 2
			if pin_ptr := cuda.malloc_device(pin_bytes) {
				if m.streams.dma_h2d_sync(pin_ptr, pinned.data, pin_bytes) == 0 {
					cache.d_pinned_blocks = unsafe { &u16(pin_ptr) }
					cache.num_pinned = pinned.len
				} else {
					cuda.free_device(pin_ptr)
				}
			}
		}
		cache.d_block_proto = proto_ptr
		cache.d_dyn_hot_blocks = unsafe { &u16(dyn_ptr) }
		cache.lm_head_w = m.act.lm_head_w
		cache.vocab_size = vocab_size
		println('[mtp] dynamic shortlist prototypes built: nb=${total_blocks}, pinned=${cache.num_pinned}, shortlist=${req_blocks}')
	}
	return cache.d_dyn_hot_blocks, req_blocks, true
}

const draft_lm32k_vocab = 32768
const draft_lm32k_vram_floor_bytes = u64(512) * 1024 * 1024
const draft_supp_cap = 256

fn (mut rt Qwen4MtpRuntime) ensure_slot_supp_arrays(slot int) {
	mut m := rt.arenas
	for m.mtp_head.supp_ids_host.len <= slot {
		m.mtp_head.supp_ids_host << []i32{}
	}
	for m.mtp_head.supp_ids_set.len <= slot {
		m.mtp_head.supp_ids_set << map[i32]bool{}
	}
	for m.mtp_head.d_supp_ids.len <= slot {
		m.mtp_head.d_supp_ids << unsafe { &i32(nil) }
	}
	for m.mtp_head.supp_dirty.len <= slot {
		m.mtp_head.supp_dirty << false
	}
}

// record_slot_supp_tokens tracks unique 128-token EXL3 block IDs for any token
// outside the resident draft head vocab (0..draft_lm32k_n-32 and control tail).
pub fn (mut rt Qwen4MtpRuntime) record_slot_supp_tokens(slot int, toks []u32) {
	mut m := rt.arenas
	if slot < 0 || toks.len == 0 {
		return
	}
	rt.ensure_slot_supp_arrays(slot)
	base_cov := if m.mtp_head.draft_lm32k_n > 32 {
		m.mtp_head.draft_lm32k_n - 32
	} else {
		draft_lm32k_vocab - 32
	}
	for tok in toks {
		if m.mtp_head.supp_ids_host[slot].len >= draft_supp_cap {
			break
		}
		ti := int(tok)
		if ti >= base_cov && !(ti >= 248044 && ti < 248076) {
			blk_id := i32(tok >> 7)
			if blk_id !in m.mtp_head.supp_ids_set[slot] {
				m.mtp_head.supp_ids_set[slot][blk_id] = true
				m.mtp_head.supp_ids_host[slot] << blk_id
				m.mtp_head.supp_dirty[slot] = true
			}
		}
	}
}

// sync_slot_supp_blocks_dev keeps two fixed device addresses (d_supp_blocks_active
// and d_num_supp_blocks) updated via async H2D copy so the captured MTP CUDA graph
// never invalidates or re-captures when supplement blocks grow or slots switch.
@[unsafe]
fn (mut rt Qwen4MtpRuntime) sync_slot_supp_blocks_dev(slot int) !(&i32, &i32) {
	mut m := rt.arenas
	if slot < 0 || !cuda.is_cuda_enabled() || m.device_arena.dry_run {
		return unsafe { &i32(nil) }, unsafe { &i32(nil) }
	}
	rt.ensure_slot_supp_arrays(slot)
	if m.mtp_head.d_supp_blocks_active == unsafe { nil } {
		ptr := cuda.malloc_device(u64(draft_supp_cap) * 4) or {
			return unsafe { &i32(nil) }, unsafe { &i32(nil) }
		}
		m.mtp_head.d_supp_blocks_active = unsafe { &i32(ptr) }
	}
	if m.mtp_head.d_num_supp_blocks == unsafe { nil } {
		nptr := cuda.malloc_device(4) or {
			return unsafe { &i32(nil) }, unsafe { &i32(nil) }
		}
		m.mtp_head.d_num_supp_blocks = unsafe { &i32(nptr) }
		cuda.memset_async(nptr, 0, 4, m.streams.compute)
		m.mtp_head.supp_active_count = 0
	}
	n := m.mtp_head.supp_ids_host[slot].len
	need_sync := m.mtp_head.supp_active_slot != slot || m.mtp_head.supp_dirty[slot] || m.mtp_head.supp_active_count != n
	if need_sync {
		if n > 0 {
			m.stage_aux_h2d_async(voidptr(m.mtp_head.d_supp_blocks_active), m.mtp_head.supp_ids_host[slot].data, u64(n) * 4) or {
				m.mtp_head.supp_dirty[slot] = true
				return error('sync_slot_supp_blocks_dev: failed staging supp_blocks for slot ${slot}: ${err}')
			}
		}
		n_arr := [i32(n)]
		m.stage_aux_h2d_async(voidptr(m.mtp_head.d_num_supp_blocks), n_arr.data, 4) or {
			m.mtp_head.supp_dirty[slot] = true
			return error('sync_slot_supp_blocks_dev: failed staging supp_blocks count for slot ${slot}: ${err}')
		}
		m.mtp_head.supp_dirty[slot] = false
		m.mtp_head.supp_active_slot = slot
		m.mtp_head.supp_active_count = n
	}
	return m.mtp_head.d_supp_blocks_active, m.mtp_head.d_num_supp_blocks
}

pub fn (mut rt Qwen4MtpRuntime) ensure_draft_lm32k(hidden_dim int, vocab_size int) bool {
	mut m := rt.arenas
	if !m.cfg.draft_lm_32k_enabled { return false }
	if m.mtp_head.draft_lm32k_w_i8 != unsafe { nil } && m.mtp_head.draft_lm32k_sc_f16 != unsafe { nil }
		&& m.mtp_head.draft_lm32k_ids != unsafe { nil } && m.mtp_head.draft_lm32k_lm_w == m.act.lm_head_w {
		return true
	}
	if m.mtp_head.draft_lm32k_tried || !cuda.is_cuda_enabled() || m.device_arena.dry_run
		|| m.act.lm_head_w == unsafe { nil } {
		return false
	}
	m.mtp_head.draft_lm32k_tried = true
	draft_n := draft_lm32k_vocab
	w_bytes := if hidden_dim > 0 { u64(draft_n) * u64(hidden_dim) } else { u64(0) }
	sc_bytes := if hidden_dim > 0 { u64(draft_n) * u64(hidden_dim / 128) * 2 } else { u64(0) }
	id_bytes := u64(draft_n) * 4
	need := w_bytes + sc_bytes + id_bytes
	need_mb := need / (1024 * 1024)
	exl3 := m.act.lm_head_exl3
	free_b, _ := cuda.mem_info_bytes() or {
		println('[draft_lm32k] active=false reason=mem_info_err free_mb=0 need_mb=${need_mb} lm_head_exl3=${exl3}')
		return false
	}
	free_mb := free_b / (1024 * 1024)
	if !exl3 || hidden_dim <= 0 || (hidden_dim & 127) != 0 || vocab_size < draft_lm32k_vocab
		|| free_b <= need + draft_lm32k_vram_floor_bytes {
		reason := if !exl3 {
			'not_exl3'
		} else if free_b <= need + draft_lm32k_vram_floor_bytes {
			'low_vram'
		} else {
			'bad_dims'
		}
		println('[draft_lm32k] active=false reason=${reason} free_mb=${free_mb} need_mb=${need_mb} lm_head_exl3=${exl3}')
		return false
	}
	// Draft LM-head weights are persistent model weights: allocate them from the
	// model's ChunkedWeightArena so ownership/teardown is centralized (freed by
	// weight_arena.free_all() in close()) and runtime utilization is observable.
	_, _, draft_arena_base := m.weight_arena.alloc(need) or {
		println('[draft_lm32k] active=false reason=arena_alloc free_mb=${free_mb} need_mb=${need_mb} lm_head_exl3=${exl3}')
		return false
	}
	w_ptr := draft_arena_base
	sc_ptr := unsafe { voidptr(u64(draft_arena_base) + w_bytes) }
	id_ptr := unsafe { voidptr(u64(draft_arena_base) + w_bytes + sc_bytes) }
	rc := cuda.build_draft_lm_head_32k_exl3(m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh,
		unsafe { &i8(w_ptr) }, sc_ptr, unsafe { &i32(id_ptr) }, i32(hidden_dim), i32(vocab_size),
		i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb), i32(draft_n), m.streams.compute)
	if rc != 0 {
		// Arena-owned buffers are reclaimed by weight_arena.free_all() at close().
		println('[draft_lm32k] active=false reason=build_rc_${rc} free_mb=${free_mb} need_mb=${need_mb} lm_head_exl3=${exl3}')
		return false
	}
	m.mtp_head.draft_lm32k_w_i8, m.mtp_head.draft_lm32k_sc_f16, m.mtp_head.draft_lm32k_ids = unsafe { &i8(w_ptr) }, sc_ptr, unsafe { &i32(id_ptr) }
	m.mtp_head.draft_lm32k_n, m.mtp_head.draft_lm32k_lm_w = draft_n, m.act.lm_head_w
	println('[draft_lm32k] active=true reason=ok free_mb=${free_mb} need_mb=${need_mb} lm_head_exl3=${exl3}')
	return true
}

pub fn (mut rt Qwen4MtpRuntime) mirror_mtp_sealkv_if_pending() ! {
	mut m := rt.arenas
	if !m.cfg.sealkv_enabled || !m.kv_bufs.mirror_pending || !m.mtp_head.active
		|| !cuda.is_cuda_enabled() || m.kv_bufs.sealkv_fp16 == unsafe { nil }
		|| m.kv_bufs.layer_sk_stride == 0 || m.kv_bufs.mirror_phys < 0 {
		return
	}
	ki := m.mtp_head.kv_layer_idx
	if ki < 0 || ki >= m.kv_bufs.kv_num_layers {
		return
	}
	if m.manifest.cfg.num_key_value_heads <= 0 || m.manifest.cfg.head_dim <= 0
		|| m.cfg.page_size <= 0 {
		return error('mtp sealkv frontier mirror: invalid config dims (kv_heads=${m.manifest.cfg.num_key_value_heads}, head_dim=${m.manifest.cfg.head_dim}, page_size=${m.cfg.page_size})')
	}
	num_kv_heads := m.manifest.cfg.num_key_value_heads
	head_dim := m.manifest.cfg.head_dim
	ps := m.cfg.page_size
	mk_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + u64(ki) * m.kv_bufs.layer_k_stride) }
	mk_scales := unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + u64(ki) * m.kv_bufs.layer_ks_stride) }
	mk_mean := unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + u64(ki) * m.kv_bufs.layer_km_stride) }
	mv_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + u64(ki) * m.kv_bufs.layer_v_stride) }
	mv_scales := unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + u64(ki) * m.kv_bufs.layer_vs_stride) }
	mk_fp16 := unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + u64(ki) * m.kv_bufs.layer_sk_stride) }
	desc_val := cuda.EsGraphDesc{
		active_rows: 1
		bucket_rows: 1
	}
	rc_mp := cuda.nvfp4_mirror_page(mk_nvfp4, mk_scales, mk_mean, mv_nvfp4, mv_scales, mk_fp16, &desc_val, i32(m.kv_bufs.mirror_page), i32(m.kv_bufs.mirror_phys), i32(m.kv_bufs.mirror_slot), i32(num_kv_heads), i32(head_dim), i32(ps), m.streams.compute)
	if rc_mp != 0 {
		return error('mtp sealkv frontier mirror failed (kv layer ${ki}): rc=${rc_mp}')
	}
	m.kv_bufs.mirror_pending = false
}

pub fn (rt &Qwen4MtpRuntime) mtp_kv_len(slot int) int {
	m := rt.arenas
	if slot >= 0 && slot < m.mtp_head.kv_len.len {
		return m.mtp_head.kv_len[slot]
	}
	return 0
}

pub fn (mut rt Qwen4MtpRuntime) set_mtp_kv_len(slot int, val int) {
	mut m := rt.arenas
	if slot < 0 {
		return
	}
	for m.mtp_head.kv_len.len <= slot {
		m.mtp_head.kv_len << 0
	}
	m.mtp_head.kv_len[slot] = val
}

pub fn (rt &Qwen4MtpRuntime) mtp_last_draft_steps(slot int) int {
	m := rt.arenas
	if slot >= 0 && slot < m.mtp_head.last_draft_steps.len {
		return m.mtp_head.last_draft_steps[slot]
	}
	return 0
}

pub fn (mut rt Qwen4MtpRuntime) set_mtp_last_draft_steps(slot int, val int) {
	mut m := rt.arenas
	if slot < 0 {
		return
	}
	for m.mtp_head.last_draft_steps.len <= slot {
		m.mtp_head.last_draft_steps << 0
	}
	m.mtp_head.last_draft_steps[slot] = val
}

// destroy_mtp_step_graph destroys step_graph/step_exec and releases any held
// stream graph-pin refcount exactly once (zero double-unpin, zero leaked pin).
pub fn destroy_mtp_step_graph(mut head infra.MtpHeadDesc) {
	if head.step_graph != unsafe { nil } || head.step_exec != unsafe { nil } {
		cuda.graph_destroy_pair(head.step_graph, head.step_exec)
		head.step_graph = unsafe { nil }
		head.step_exec = unsafe { nil }
		head.step_graph_captured = false
	}
	if head.step_graph_pin_held {
		s := head.step_graph_pin_stream
		head.step_graph_pin_held = false
		head.step_graph_pin_stream = unsafe { nil }
		rc := cuda.stream_graph_pin_end(s)
		if rc != 0 {
			eprintln('[mtp] stream_graph_pin_end failed: rc=${rc}')
		}
	}
}

fn abort_mtp_capture(stream cuda.Stream) {
	mut gr := cuda.Graph(unsafe { nil })
	mut ex := cuda.GraphExec(unsafe { nil })
	if cuda.stream_end_capture_and_instantiate(stream, &gr, &ex) == 0 {
		cuda.graph_destroy_pair(gr, ex)
	}
}

pub fn (mut rt Qwen4MtpRuntime) forward_mtp_draft(hidden_ptr voidptr, prev_tokens []u32, num_drafts int, dry_run bool, base_pos_opt ...int) !infra.MtpDraftResult {
	mut m := rt.arenas
	if num_drafts <= 0 {
		return infra.MtpDraftResult{}
	}
	base_pos := if base_pos_opt.len > 0 && base_pos_opt[0] >= 0 { base_pos_opt[0] } else { 0 }
	slot := if base_pos_opt.len > 1 && base_pos_opt[1] >= 0 { base_pos_opt[1] } else { 0 }
	cur_kv_len := rt.mtp_kv_len(slot)
	bsz := if prev_tokens.len > 0 { prev_tokens.len } else { 1 }
	if m.manifest.cfg.hidden_size <= 0 || m.manifest.cfg.num_attention_heads <= 0
		|| m.manifest.cfg.num_key_value_heads <= 0 || m.manifest.cfg.head_dim <= 0
		|| m.manifest.cfg.vocab_size <= 0 || m.manifest.cfg.hc_count <= 0
		|| m.manifest.cfg.hc_lowrank <= 0 {
		return error('forward_mtp_draft: invalid model config dims (hidden=${m.manifest.cfg.hidden_size}, q_heads=${m.manifest.cfg.num_attention_heads}, kv_heads=${m.manifest.cfg.num_key_value_heads}, head_dim=${m.manifest.cfg.head_dim}, vocab=${m.manifest.cfg.vocab_size}, hc_count=${m.manifest.cfg.hc_count}, hc_lowrank=${m.manifest.cfg.hc_lowrank})')
	}
	hidden_dim := m.manifest.cfg.hidden_size
	num_q_heads := m.manifest.cfg.num_attention_heads
	num_kv_heads := m.manifest.cfg.num_key_value_heads
	head_dim := m.manifest.cfg.head_dim
	if m.manifest.cfg.rotary_dim < 0 || m.manifest.cfg.rotary_dim > head_dim {
		return error('forward_mtp_draft: invalid rotary_dim=${m.manifest.cfg.rotary_dim} (head_dim=${head_dim})')
	}
	rotary_dim := if m.manifest.cfg.rotary_dim > 0 { m.manifest.cfg.rotary_dim } else { head_dim }
	num_experts := m.manifest.cfg.num_experts
	top_k := m.manifest.cfg.num_experts_per_tok
	moe_inter_dim := m.manifest.cfg.moe_intermediate_size
	if num_experts < 0 || top_k < 0 || moe_inter_dim < 0 {
		return error('forward_mtp_draft: negative MoE config dims (num_experts=${num_experts}, top_k=${top_k}, moe_inter_dim=${moe_inter_dim})')
	}
	if num_experts > 0 && (moe_inter_dim <= 0 || top_k <= 0 || top_k > num_experts) {
		return error('forward_mtp_draft: invalid MoE config dims (num_experts=${num_experts}, top_k=${top_k}, moe_inter_dim=${moe_inter_dim})')
	}
	shared_inter_dim := if m.manifest.cfg.shared_expert_intermediate_size > 0 {
		m.manifest.cfg.shared_expert_intermediate_size
	} else {
		moe_inter_dim
	}
	vocab_size := m.manifest.cfg.vocab_size
	eps := if m.manifest.cfg.rms_norm_eps > 0 { m.manifest.cfg.rms_norm_eps } else { f32(1e-6) }
	orig_max := if m.manifest.cfg.original_max_position_embeddings > 0 {
		m.manifest.cfg.original_max_position_embeddings
	} else if m.manifest.cfg.max_position_embeddings > 0 {
		m.manifest.cfg.max_position_embeddings
	} else {
		return error('forward_mtp_draft: missing original_max_position_embeddings and max_position_embeddings')
	}
	theta := if m.manifest.cfg.rope_theta > 1.0 {
		m.manifest.cfg.rope_theta
	} else {
		f32(10000000.0)
	}
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	hc_mult := m.manifest.cfg.hc_count
	hc_lowrank := m.manifest.cfg.hc_lowrank
	prune := if m.cfg.moe_conf_topk { m.cfg.moe_conf_thresh } else { f32(0.0) }

	mut drafts := []i32{len: num_drafts * bsz}
	mut trace := []string{cap: num_drafts}
	mut cur_hidden := voidptr(unsafe { hidden_ptr })
	mut cur_toks := []i32{len: bsz}
	for b := 0; b < bsz; b++ {
		cur_toks[b] = if b < prev_tokens.len { i32(prev_tokens[b]) } else { i32(0) }
	}

	gkey := cuda.GraphBucketKey{
		bucket_rows:       m.graph_runner.select_bucket(bsz)
		max_seq_pages:     m.graph_runner.max_seq_pages
		lm_head_screen:    m.cfg.lm_head_screen_enabled && m.act.lm_head_exl3 && m.act.lm_head_bpw > 4 && m.act.lm_head_screen_hi != unsafe { nil } && m.act.lm_head_screen_sc != unsafe { nil }
		moe_conf_topk:     m.cfg.moe_conf_topk
		moe_conf_thresh:   if m.cfg.moe_conf_topk { m.cfg.moe_conf_thresh } else { f32(0.0) }
		// root_stride == 1 in MTP (bsz == r), so moe_spec_budget_f32 never launches (matches qwen4_forward.v).
		moe_budget_tokens: 0
		aqua_active:       rt.aqua_enabled
		sgf_active:        rt.sgf_enabled
		lora_id:           rt.lora_stack.graph_cache_key()
	}
	mut desc_val := cuda.EsGraphDesc{
		active_rows:     i32(bsz)
		bucket_rows:     i32(if gkey.bucket_rows > 0 { gkey.bucket_rows } else { bsz })
		max_seq_pages:   i32(m.graph_runner.max_seq_pages)
		extra_tokens:    1
		d_cache_seqlens: m.kv_bufs.d_seqlens
		d_block_table:   m.kv_bufs.d_block_table
		d_row_ids:       m.kv_bufs.d_slots
	}
	if m.kv_bufs.d_block_table == unsafe { nil } {
		if entry := m.graph_runner.entries[gkey.str_key()] {
			desc_val = entry.desc
			desc_val.active_rows = i32(bsz)
			desc_val.extra_tokens = 1
		}
	}

	is_full_mtp := !dry_run && m.mtp_head.active && m.mtp_head.fc_hidden_lin.w != unsafe { nil }
		&& m.mtp_head.fc_embed_lin.w != unsafe { nil } && m.mtp_head.layer0.q_proj != unsafe { nil }

	mut d_hot_blocks := unsafe { &u16(nil) }
	mut num_hot_blocks := 0
	mut use_dyn_shortlist := false
	mut use_draft_32k := false
	mut d_supp_ptr := unsafe { &i32(nil) }
	mut d_num_supp_ptr := unsafe { &i32(nil) }
	if is_full_mtp {
		rt.mirror_mtp_sealkv_if_pending()!
		if bsz == 1 && m.cfg.draft_lm_32k_enabled {
			use_draft_32k = rt.ensure_draft_lm32k(hidden_dim, vocab_size)
			if use_draft_32k {
				d_supp_ptr, d_num_supp_ptr = unsafe { rt.sync_slot_supp_blocks_dev(slot)! }
			}
		}
		if m.mtp_head.step_graph_captured && m.mtp_head.step_graph_draft32k != use_draft_32k {
			cuda.stream_synchronize(m.streams.compute)
			destroy_mtp_step_graph(mut m.mtp_head)
			rt.hot_cache.step_graph_warmed = false
		}
		if !use_draft_32k {
			dyn_hot, dyn_n, dyn_ok := unsafe { rt.ensure_mtp_dynamic_shortlist(hidden_dim, vocab_size) }
			if dyn_ok {
				d_hot_blocks = dyn_hot
				num_hot_blocks = dyn_n
				use_dyn_shortlist = true
			} else {
				d_hot_blocks, num_hot_blocks = unsafe { rt.ensure_mtp_hot_blocks(vocab_size) }
			}
		}
	}

	grouped_pfh := m.mtp_head.pre_fc_norm_hidden_len > 0 && m.mtp_head.pre_fc_norm_hidden_len == hc_mult * hidden_dim && m.mtp_head.streams_f32 != unsafe { nil } && m.mtp_head.normed_streams_f16 != unsafe { nil } && m.mtp_head.pre_fc_norm_hidden_w != unsafe { nil }
	step_graph_key := 's=${slot}:b=${bsz}:d32=${use_draft_32k}:ds=${use_dyn_shortlist}:gp=${grouped_pfh}:nd=${num_drafts}:i8=${m.cfg.hc_int8}:nb=${num_hot_blocks}'
	if is_full_mtp && m.mtp_head.step_graph_captured
		&& (m.mtp_head.step_graph_draft32k != use_draft_32k
		|| m.mtp_head.step_graph_key != step_graph_key) {
		cuda.stream_synchronize(m.streams.compute)
		destroy_mtp_step_graph(mut m.mtp_head)
		m.mtp_head.step_graph_key = ''
		rt.hot_cache.step_graph_warmed = false
	}
	if is_full_mtp && m.hc_slots.streams_f32 != unsafe { nil } && m.mtp_head.streams_f32 != unsafe { nil } {
		src_streams := unsafe { voidptr(u64(m.hc_slots.streams_f32) + u64(m.hc_slots.last_offset) * u64(hc_mult) * u64(hidden_dim) * 4) }
		cuda.memcpy_async(voidptr(m.mtp_head.streams_f32), src_streams, u64(bsz) * u64(hc_mult) * u64(hidden_dim) * 4, cuda.cuda_memcpy_device_to_device, m.streams.compute)
	}
	if is_full_mtp && !grouped_pfh && m.mtp_head.next_hidden != unsafe { nil } && cur_hidden != unsafe { nil } && cur_hidden != m.mtp_head.next_hidden {
		cuda.memcpy_async(m.mtp_head.next_hidden, cur_hidden, u64(bsz) * u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		cur_hidden = m.mtp_head.next_hidden
	}

	// Stage initial tokens and per-step RoPE positions / MTP KV cache lengths in pinned
	// host memory once so the draft loop runs asynchronously with zero per-step syncs.
	tok_off := 0
	pos_off := bsz
	len_off := pos_off + num_drafts * bsz
	total_meta := len_off + num_drafts * bsz
	mut use_pinned_meta := false
	mut meta_half := -1
	mut meta_i32 := unsafe { &i32(nil) }
	mut mtp_pos := []i32{len: bsz}
	mut mtp_len := []i32{len: bsz}
	slot_max_kv := m.mtp_max_kv_slots_for(slot)
	effective_kv_base := if slot_max_kv > 0 {
		mut mtp_win := new_mtp_window(slot_max_kv)
		rel, _ := mtp_win.reanchor_for_prompt(cur_kv_len, num_drafts)
		rel
	} else {
		cur_kv_len
	}
	if is_full_mtp {
		if m.mtp_head.d_tok_buf == unsafe { nil } || m.mtp_head.tok_emb_buf == unsafe { nil } || m.act.embed_w == unsafe { nil } {
			return error('MTP embedding buffers not initialized')
		}
		need_meta := u64(total_meta) * 4
		if need_meta > 0 && cuda.is_cuda_enabled() {
			meta_base, mh := m.acquire_step_meta_pinned(need_meta)!
			meta_half = mh
			meta_i32 = unsafe { &i32(meta_base) }
			for b := 0; b < bsz; b++ {
				unsafe {
					meta_i32[tok_off + b] = cur_toks[b]
				}
			}
			empty_i32 := []i32{}
	for s := 0; s < num_drafts; s++ {
				mut kv_pos := effective_kv_base + s
				if slot_max_kv > 0 && kv_pos >= slot_max_kv {
					kv_pos = slot_max_kv - 1
				}
				for b := 0; b < bsz; b++ {
					unsafe {
						meta_i32[pos_off + s * bsz + b] = i32(base_pos + s)
						meta_i32[len_off + s * bsz + b] = i32(kv_pos)
					}
				}
			}
			use_pinned_meta = true
			cuda.memcpy_async(voidptr(m.mtp_head.d_tok_buf), unsafe { voidptr(&meta_i32[tok_off]) }, u64(bsz) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		} else {
			m.stage_aux_h2d_async(voidptr(m.mtp_head.d_tok_buf), cur_toks.data, u64(bsz) * 4)!
		}
	}

	mut wrote_drafts := false
	mut mtp_capture_active := false
	mut mtp_capture_locked := false
	mut mtp_capture_pin_held := false
	mut mtp_capture_pin_stream := cuda.Stream(unsafe { nil })
	mut mtp_graph_disabled := false
	defer {
		if mtp_capture_active {
			abort_mtp_capture(m.streams.compute)
		}
		if mtp_capture_pin_held {
			ps := mtp_capture_pin_stream
			mtp_capture_pin_held = false
			mtp_capture_pin_stream = unsafe { nil }
			rc_pe := cuda.stream_graph_pin_end(ps)
			if rc_pe != 0 {
				eprintln('[mtp] defer stream_graph_pin_end failed: rc=${rc_pe}')
			}
		}
		if mtp_capture_locked && m.graph_runner.capture_mu != unsafe { nil } {
			mtp_capture_locked = false
			m.graph_runner.capture_mu.unlock()
		}
	}
	empty_i32 := []i32{}
	for s := 0; s < num_drafts; s++ {
		if dry_run {
			trace << 'mtp_step=' + s.str() + ':es_mtp_draft_step(bsz=' + bsz.str() + ',dim=' + hidden_dim.str() + ',vocab=' + vocab_size.str() + ')'
			continue
		}
		if !m.mtp_head.active {
			return error('MTP draft head not active')
		}
		if is_full_mtp {
			if mut o := rt.obs {
				o.on_stage('mtp' + s.str() + ':in', cur_hidden, bsz, hidden_dim, false)!
			}
			mut pos_src := voidptr(0)
			mut len_src := voidptr(0)
			if use_pinned_meta {
				pos_src = unsafe { voidptr(&meta_i32[pos_off + s * bsz]) }
				len_src = unsafe { voidptr(&meta_i32[len_off + s * bsz]) }
			} else {
				mut kv_pos := effective_kv_base + s
				if slot_max_kv > 0 && kv_pos >= slot_max_kv {
					kv_pos = slot_max_kv - 1
				}
				for b := 0; b < bsz; b++ {
					mtp_pos[b] = i32(base_pos + s)
					mtp_len[b] = i32(kv_pos)
				}
				pos_src = mtp_pos.data
				len_src = mtp_len.data
			}
			if m.kv_bufs.d_positions != unsafe { nil } {
				cuda.memcpy_async(voidptr(m.kv_bufs.d_positions), pos_src, u64(bsz) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
			if m.kv_bufs.d_seqlens != unsafe { nil } {
				cuda.memcpy_async(voidptr(m.kv_bufs.d_seqlens), len_src, u64(bsz) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
			if desc_val.d_cache_seqlens != unsafe { nil } && voidptr(desc_val.d_cache_seqlens) != voidptr(m.kv_bufs.d_seqlens) {
				cuda.memcpy_async(voidptr(desc_val.d_cache_seqlens), len_src, u64(bsz) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			}
			obs_active := if o := rt.obs { o.is_active() } else { false }
			use_mtp_argmax := bsz == 1 && m.act.lm_head_w != unsafe { nil } && m.act.lm_head_exl3 && (vocab_size & 127) == 0 && (hidden_dim & 15) == 0 && !obs_active
			can_mtp_graph := !mtp_graph_disabled && (grouped_pfh || (m.mtp_head.streams_f32 != unsafe { nil } && m.mtp_head.next_hidden != unsafe { nil })) && use_mtp_argmax && cuda.is_cuda_enabled() && !obs_active && m.cfg.graph_buckets.len > 0 && m.mtp_head.draft_tok_buf != unsafe { nil }
			use_mtp_int8 := m.cfg.hc_int8
			step_dst := unsafe { &i32(u64(m.mtp_head.draft_tok_buf) + u64(s * bsz) * 4) }
			if can_mtp_graph && m.mtp_head.step_graph_captured && m.mtp_head.step_exec != unsafe { nil } {
				rc_gl := cuda.graph_launch(m.mtp_head.step_exec, m.streams.compute)
				if rc_gl != 0 {
					return error('mtp cudaGraphLaunch failed: rc=${rc_gl}')
				}
				cuda.memcpy_async(voidptr(step_dst), voidptr(m.mtp_head.d_tok_buf), u64(4), cuda.cuda_memcpy_device_to_device, m.streams.compute)
				wrote_drafts = true
				cur_hidden = m.mtp_head.next_hidden
				continue
			}
			// Warm up once un-captured so lazy device scratches initialize before graph capture.
			mut capturing_mtp := can_mtp_graph && !m.mtp_head.step_graph_captured && rt.hot_cache.step_graph_warmed
			if capturing_mtp {
				m.graph_runner.lock_capture()
				mtp_capture_locked = true
				if m.mtp_head.step_graph_captured {
					capturing_mtp = false
					mtp_capture_locked = false
					m.graph_runner.capture_mu.unlock()
				} else {
					if m.graph_runner.aux_stream != unsafe { nil } {
						cuda.stream_synchronize(m.graph_runner.aux_stream)
					}
					if m.graph_runner.dma_stream != unsafe { nil } {
						cuda.stream_synchronize(m.graph_runner.dma_stream)
					}
					rc_pin := cuda.stream_graph_pin_begin(m.streams.compute)
					if rc_pin == 0 {
						mtp_capture_pin_held = true
						mtp_capture_pin_stream = m.streams.compute
					} else {
						eprintln('[mtp] stream_graph_pin_begin failed: rc=${rc_pin}')
					}
					if cuda.stream_begin_capture(m.streams.compute) != 0 {
						if mtp_capture_pin_held {
							ps := mtp_capture_pin_stream
							mtp_capture_pin_held = false
							mtp_capture_pin_stream = unsafe { nil }
							rc_pe := cuda.stream_graph_pin_end(ps)
							if rc_pe != 0 {
								eprintln('[mtp] begin_capture fail stream_graph_pin_end failed: rc=${rc_pe}')
							}
						}
						capturing_mtp = false
						mtp_graph_disabled = true
						mtp_capture_locked = false
						m.graph_runner.capture_mu.unlock()
					} else {
						mtp_capture_active = true
					}
				}
			}
			// 1. Embed device-resident d_tok_buf -> pre_fc_norm_embedding -> fc_embedding
			rc_emb := cuda.embed_lookup_f16(m.mtp_head.d_tok_buf, m.act.embed_w, m.mtp_head.tok_emb_buf, i32(bsz), i32(hidden_dim), i32(vocab_size), m.streams.compute)
			if rc_emb != 0 {
				return error('mtp embed_lookup_f16 failed: rc=${rc_emb}')
			}
			if m.mtp_head.pre_fc_norm_embed_w != unsafe { nil } {
				rc_ne := cuda.rmsnorm_f16(m.mtp_head.tok_emb_buf, m.mtp_head.pre_fc_norm_embed_w, unsafe { nil }, m.act.normed, i32(bsz), i32(hidden_dim), eps, 0, 1, m.streams.compute)
				if rc_ne != 0 {
					return error('mtp pre_fc_norm_embedding failed: rc=${rc_ne}')
				}
			} else {
				cuda.memcpy_async(m.act.normed, m.mtp_head.tok_emb_buf, u64(bsz) * u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			}
			rc_fe := m.run_linear(m.act.normed, &m.mtp_head.fc_embed_lin, m.mtp_head.tok_emb_buf, bsz, hidden_dim, hidden_dim)
			if rc_fe != 0 {
				return error('mtp fc_embedding failed: rc=${rc_fe}')
			}

			// 2. Collapse mtp_streams_f32 (or trunk stream tap) -> pre_fc_norm_hidden -> fc_hidden -> expand + add fc_embedding
			if grouped_pfh {
				rc_ng := cuda.rmsnorm_grouped_f32_f16(m.mtp_head.streams_f32, m.mtp_head.pre_fc_norm_hidden_w, m.mtp_head.normed_streams_f16, i32(bsz * hc_mult), i32(hc_mult), i32(hidden_dim), eps, 1, m.streams.compute)
				if rc_ng != 0 {
					return error('mtp grouped pre_fc_norm_hidden failed: rc=${rc_ng}')
				}
				rc_fh_g := m.run_linear(m.mtp_head.normed_streams_f16, &m.mtp_head.fc_hidden_lin, m.mtp_head.next_hidden, bsz * hc_mult, hidden_dim, hidden_dim)
				if rc_fh_g != 0 {
					return error('mtp grouped fc_hidden failed: rc=${rc_fh_g}')
				}
				rc_ct := cuda.cast_f16_to_f32(m.mtp_head.next_hidden, m.mtp_head.streams_f32, i32(bsz * hc_mult * hidden_dim), m.streams.compute)
				if rc_ct != 0 {
					return error('mtp grouped fc cast failed: rc=${rc_ct}')
				}
				rc_add_g := cuda.gr_apply_f32(m.mtp_head.streams_f32, m.mtp_head.tok_emb_buf, m.mtp_head.ones_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				if rc_add_g != 0 {
					return error('mtp grouped stream embed add failed: rc=${rc_add_g}')
				}
			}
			mut h_in := cur_hidden
			if !grouped_pfh && m.mtp_head.mixer_hc_norm_w != unsafe { nil } && m.mtp_head.streams_f32 != unsafe { nil } {
				rc_col := if m.cfg.hc_int8 && bsz <= 15 && m.mtp_head.mixer_hc_down_i8 != unsafe { nil } && m.mtp_head.mixer_hc_up_i8 != unsafe { nil } {
					cuda.gr_mix_int8_f32(m.mtp_head.streams_f32, m.mtp_head.mixer_hc_norm_w, m.mtp_head.mixer_hc_down_i8, m.mtp_head.mixer_hc_down_sc, m.mtp_head.mixer_hc_up_i8, m.mtp_head.mixer_hc_up_sc, unsafe { nil }, unsafe { nil }, eps, unsafe { nil }, m.act.residual, unsafe { nil }, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				} else {
					cuda.hc_collapse_f16(m.mtp_head.streams_f32, m.mtp_head.mixer_hc_norm_w, m.mtp_head.mixer_hc_down_w, m.mtp_head.mixer_hc_up_w, eps, m.act.residual, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				}
				if rc_col == 0 {
					h_in = m.act.residual
				}
			}
			if !grouped_pfh {
				if m.mtp_head.pre_fc_norm_hidden_w != unsafe { nil } && h_in != unsafe { nil } {
					rc_nh := cuda.rmsnorm_f16(h_in, m.mtp_head.pre_fc_norm_hidden_w, unsafe { nil }, m.act.normed, i32(bsz), i32(hidden_dim), eps, 0, 1, m.streams.compute)
					if rc_nh != 0 {
						return error('mtp pre_fc_norm_hidden failed: rc=${rc_nh}')
					}
				} else if h_in != unsafe { nil } {
					cuda.memcpy_async(m.act.normed, h_in, u64(bsz) * u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
				}
				rc_fh := m.run_linear(m.act.normed, &m.mtp_head.fc_hidden_lin, m.mtp_head.next_hidden, bsz, hidden_dim, hidden_dim)
				if rc_fh != 0 {
					return error('mtp fc_hidden failed: rc=${rc_fh}')
				}
				rc_ex := cuda.hc_expand_f32(m.mtp_head.next_hidden, m.mtp_head.streams_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				if rc_ex != 0 {
					return error('mtp hc_expand_f32 failed: rc=${rc_ex}')
				}
				rc_add_e := cuda.gr_apply_f32(m.mtp_head.streams_f32, m.mtp_head.tok_emb_buf, m.mtp_head.ones_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				if rc_add_e != 0 {
					return error('mtp stream embed add failed: rc=${rc_add_e}')
				}
			}

			// 3. Execute mtp.layers.0 (4-stream HC -> QSA full attention + sigmoid gate -> HC apply -> HC mix -> 512-expert MoE + shared -> HC apply)
			lw := m.mtp_head.layer0
			if lw.attn_hc_norm_w != unsafe { nil } {
				rc_gm := if use_mtp_int8 && bsz <= 15 && lw.attn_hc_down_i8 != unsafe { nil } && lw.attn_hc_up_i8 != unsafe { nil } && lw.attn_hc_inject_i8 != unsafe { nil } {
					cuda.gr_mix_int8_f32(m.mtp_head.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_i8, lw.attn_hc_down_sc, lw.attn_hc_up_i8, lw.attn_hc_up_sc, lw.attn_hc_inject_i8, lw.attn_hc_inject_sc, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				} else {
					cuda.gr_mix_f32(m.mtp_head.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, lw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				}
				if rc_gm != 0 {
					return error('mtp attn gr_mix_f32 failed: rc=${rc_gm}')
				}
			}
			rt.run_qsa_attn_cb(&lw, 'mtp.layers.0', false, m.mtp_head.kv_layer_idx, 0, slot, bsz, bsz, 1, cur_kv_len + s, base_pos + s, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, eps, theta, orig_max, sm_scale, 1, false, false, false, unsafe { &u16(nil) }, voidptr(&desc_val), m.act.normed, empty_i32, empty_i32)!
			mtp_fuse_mlp := use_mtp_int8 && bsz <= 15 && lw.mlp_hc_norm_w != unsafe { nil }
				&& lw.mlp_hc_down_i8 != unsafe { nil } && lw.mlp_hc_up_i8 != unsafe { nil } && lw.mlp_hc_inject_i8 != unsafe { nil }
			if lw.attn_hc_norm_w != unsafe { nil } {
				rc_ga := if mtp_fuse_mlp {
					cuda.gr_apply_and_norm_quant_int8_f32(m.mtp_head.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, eps, i32(bsz), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				} else {
					cuda.gr_apply_f32(m.mtp_head.streams_f32, m.act.normed, m.hc_slots.post_a_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				}
				if rc_ga != 0 {
					return error('mtp attn gr_apply_f32 failed: rc=${rc_ga}')
				}
			}
			if lw.mlp_hc_norm_w != unsafe { nil } {
				rc_gm := if use_mtp_int8 && bsz <= 15 && lw.mlp_hc_down_i8 != unsafe { nil } && lw.mlp_hc_up_i8 != unsafe { nil } && lw.mlp_hc_inject_i8 != unsafe { nil } {
					if mtp_fuse_mlp && lw.attn_hc_norm_w != unsafe { nil } {
						cuda.gr_mix_int8_prenorm_f32(m.mtp_head.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i8, lw.mlp_hc_down_sc, lw.mlp_hc_up_i8, lw.mlp_hc_up_sc, lw.mlp_hc_inject_i8, lw.mlp_hc_inject_sc, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					} else {
						cuda.gr_mix_int8_f32(m.mtp_head.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i8, lw.mlp_hc_down_sc, lw.mlp_hc_up_i8, lw.mlp_hc_up_sc, lw.mlp_hc_inject_i8, lw.mlp_hc_inject_sc, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					}
				} else {
					cuda.gr_mix_f32(m.mtp_head.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_w, lw.mlp_hc_up_w, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				}
				if rc_gm != 0 {
					return error('mtp mlp gr_mix_f32 failed: rc=${rc_gm}')
				}
			}
			rt.run_moe_exl3_cb(&lw, 'mtp.layers.0', bsz, hidden_dim, moe_inter_dim, shared_inter_dim, num_experts, top_k, prune, false)!
			mtp_fuse_mix := use_mtp_int8 && bsz <= 15 && m.mtp_head.mixer_hc_norm_w != unsafe { nil }
				&& m.mtp_head.mixer_hc_down_i8 != unsafe { nil } && m.mtp_head.mixer_hc_up_i8 != unsafe { nil }
			if lw.mlp_hc_norm_w != unsafe { nil } {
				rc_ga := if mtp_fuse_mix {
					cuda.gr_apply_and_norm_quant_int8_f32(m.mtp_head.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, m.mtp_head.mixer_hc_norm_w, eps, i32(bsz), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				} else {
					cuda.gr_apply_f32(m.mtp_head.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, i32(bsz), i32(hidden_dim), i32(hc_mult), m.streams.compute)
				}
				if rc_ga != 0 {
					return error('mtp mlp gr_apply_f32 failed: rc=${rc_ga}')
				}
			}

			// 4. mtp.hyper_connection_mixer collapse -> shared lm_head -> greedy argmax
			if m.mtp_head.mixer_hc_norm_w != unsafe { nil } {
				rc_col := if use_mtp_int8 && bsz <= 15 && m.mtp_head.mixer_hc_down_i8 != unsafe { nil } && m.mtp_head.mixer_hc_up_i8 != unsafe { nil } {
					if mtp_fuse_mix && lw.mlp_hc_norm_w != unsafe { nil } {
						cuda.gr_mix_int8_prenorm_f32(m.mtp_head.streams_f32, m.mtp_head.mixer_hc_norm_w, m.mtp_head.mixer_hc_down_i8, m.mtp_head.mixer_hc_down_sc, m.mtp_head.mixer_hc_up_i8, m.mtp_head.mixer_hc_up_sc, unsafe { nil }, unsafe { nil }, eps, unsafe { nil }, m.mtp_head.next_hidden, unsafe { nil }, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					} else {
						cuda.gr_mix_int8_f32(m.mtp_head.streams_f32, m.mtp_head.mixer_hc_norm_w, m.mtp_head.mixer_hc_down_i8, m.mtp_head.mixer_hc_down_sc, m.mtp_head.mixer_hc_up_i8, m.mtp_head.mixer_hc_up_sc, unsafe { nil }, unsafe { nil }, eps, unsafe { nil }, m.mtp_head.next_hidden, unsafe { nil }, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					}
				} else {
					cuda.hc_collapse_f16(m.mtp_head.streams_f32, m.mtp_head.mixer_hc_norm_w, m.mtp_head.mixer_hc_down_w, m.mtp_head.mixer_hc_up_w, eps, m.mtp_head.next_hidden, i32(bsz), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				}
				if rc_col != 0 {
					return error('mtp mixer hc_collapse_f16 failed: rc=${rc_col}')
				}
			}
			if use_mtp_argmax && m.mtp_head.draft_tok_buf != unsafe { nil } {
				arg_dst := if capturing_mtp { m.mtp_head.d_tok_buf } else { step_dst }
				if use_draft_32k {
					rc_32k := cuda.draft_lm_head_32k_argmax_v2(m.mtp_head.next_hidden, m.mtp_head.draft_lm32k_w_i8, m.mtp_head.draft_lm32k_sc_f16, m.mtp_head.draft_lm32k_ids, i32(m.mtp_head.draft_lm32k_n), m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh, d_supp_ptr, d_num_supp_ptr, i32(hidden_dim), i32(vocab_size), i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb), arg_dst, m.streams.compute)
					if rc_32k != 0 {
						return error('mtp draft_lm_head_32k_argmax_v2 failed: rc=${rc_32k}')
					}
				} else {
					if use_dyn_shortlist {
						cache := &rt.hot_cache
						eff_pinned := if cache.num_pinned < num_hot_blocks {
							cache.num_pinned
						} else {
							num_hot_blocks
						}
						rc_sel := cuda.mtp_select_hot_blocks_f16(m.mtp_head.next_hidden, cache.d_block_proto, cache.d_pinned_blocks, i32(eff_pinned), cache.d_dyn_hot_blocks, i32(num_hot_blocks), i32(vocab_size >> 7), i32(hidden_dim), m.streams.compute)
						if rc_sel != 0 {
							return error('mtp_select_hot_blocks_f16 failed: rc=${rc_sel}')
						}
					}
					rc_arg := cuda.gemv_exl3_argmax_f16(m.mtp_head.next_hidden, m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh, arg_dst, i32(hidden_dim), i32(vocab_size), i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb), d_hot_blocks, i32(num_hot_blocks), m.streams.compute)
					if rc_arg != 0 {
						return error('mtp gemv_exl3_argmax_f16 failed: rc=${rc_arg}')
					}
				}
				if capturing_mtp {
					mtp_capture_active = false
					mut gr := cuda.Graph(unsafe { nil })
					mut ex := cuda.GraphExec(unsafe { nil })
					rc_ec := cuda.stream_end_capture_and_instantiate(m.streams.compute, &gr, &ex)
					if rc_ec == 0 {
						if m.mtp_head.step_graph_pin_held {
							old_ps := m.mtp_head.step_graph_pin_stream
							m.mtp_head.step_graph_pin_held = false
							m.mtp_head.step_graph_pin_stream = unsafe { nil }
							rc_old := cuda.stream_graph_pin_end(old_ps)
							if rc_old != 0 {
								eprintln('[mtp] replace stream_graph_pin_end failed: rc=${rc_old}')
							}
						}
						if mtp_capture_pin_held {
							m.mtp_head.step_graph_pin_held = true
							m.mtp_head.step_graph_pin_stream = mtp_capture_pin_stream
							mtp_capture_pin_held = false
							mtp_capture_pin_stream = unsafe { nil }
						}
						m.mtp_head.step_graph = gr
						m.mtp_head.step_exec = ex
						m.mtp_head.step_graph_captured = true
						m.mtp_head.step_graph_draft32k = use_draft_32k
						m.mtp_head.step_graph_key = step_graph_key
					} else if mtp_capture_pin_held {
						ps := mtp_capture_pin_stream
						mtp_capture_pin_held = false
						mtp_capture_pin_stream = unsafe { nil }
						rc_pe := cuda.stream_graph_pin_end(ps)
						if rc_pe != 0 {
							eprintln('[mtp] end_capture fail stream_graph_pin_end failed: rc=${rc_pe}')
						}
					}
					if mtp_capture_locked && m.graph_runner.capture_mu != unsafe { nil } {
						mtp_capture_locked = false
						m.graph_runner.capture_mu.unlock()
					}
					if rc_ec != 0 {
						mtp_graph_disabled = true
						s--
						continue
					}
					rc_gl := cuda.graph_launch(m.mtp_head.step_exec, m.streams.compute)
					if rc_gl != 0 {
						return error('mtp cudaGraphLaunch(first) failed: rc=${rc_gl}')
					}
					cuda.memcpy_async(voidptr(step_dst), voidptr(m.mtp_head.d_tok_buf), u64(4), cuda.cuda_memcpy_device_to_device, m.streams.compute)
				} else {
					if can_mtp_graph && !mtp_graph_disabled && !m.mtp_head.step_graph_captured {
						rt.hot_cache.step_graph_warmed = true
					}
					if s + 1 < num_drafts {
						cuda.memcpy_async(voidptr(m.mtp_head.d_tok_buf), voidptr(step_dst), u64(bsz) * 4, cuda.cuda_memcpy_device_to_device, m.streams.compute)
					}
				}
				wrote_drafts = true
			} else if m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil } && m.mtp_head.logits_buf != unsafe { nil } && m.mtp_head.draft_tok_buf != unsafe { nil } {
				lm_lin := infra.LinearTensor{
					w:         m.act.lm_head_w
					sc:        m.act.lm_head_sc
					suh:       m.act.lm_head_suh
					svh:       m.act.lm_head_svh
					is_exl3:   m.act.lm_head_exl3
					bpw:       m.act.lm_head_bpw
					cb:        m.act.lm_head_cb
					global_sc: m.act.lm_head_gsc
				}
				if !dry_run {
					if mut o := rt.obs {
						o.on_stage('mtp' + s.str() + ':hidden', m.mtp_head.next_hidden, bsz, hidden_dim, false)!
					}
				}
				rc_lm := m.run_linear(m.mtp_head.next_hidden, &lm_lin, m.act.logits_f16, bsz, hidden_dim, vocab_size)
				if rc_lm != 0 {
					return error('mtp lm_head failed: rc=${rc_lm}')
				}
				rc_cast := cuda.cast_f16_to_f32(m.act.logits_f16, m.mtp_head.logits_buf, i32(bsz * vocab_size), m.streams.compute)
				if rc_cast != 0 {
					return error('mtp cast_f16_to_f32 failed: rc=${rc_cast}')
				}
				if !dry_run {
					if mut o := rt.obs {
						o.on_stage('mtp' + s.str() + ':logits', m.mtp_head.logits_buf, bsz, vocab_size, true)!
					}
				}
				rc_samp := cuda.sample_top_k_p(m.mtp_head.logits_buf, unsafe { nil }, unsafe { nil }, step_dst, unsafe { nil }, i32(bsz), i32(vocab_size), 0, f32(0.0), i32(1), f32(1.0), f32(1.0), f32(0.0), f32(0.0), u64(s + 1), m.streams.compute)
				if rc_samp != 0 {
					return error('mtp sample_top_k_p failed: rc=${rc_samp}')
				}
				if s + 1 < num_drafts {
					cuda.memcpy_async(voidptr(m.mtp_head.d_tok_buf), voidptr(step_dst), u64(bsz) * 4, cuda.cuda_memcpy_device_to_device, m.streams.compute)
				}
				wrote_drafts = true
			}
			cur_hidden = m.mtp_head.next_hidden
			continue
		}

		if cur_hidden == unsafe { nil } || m.mtp_head.proj_w == unsafe { nil } || m.mtp_head.next_hidden == unsafe { nil } {
			return error('MTP draft head buffers not initialized')
		}
		step_dst := unsafe { &i32(u64(m.mtp_head.draft_tok_buf) + u64(s * bsz) * 4) }
		rc := cuda.mtp_draft_step(cur_hidden, m.act.normed, m.mtp_head.proj_w, m.mtp_head.norm_w, m.mtp_head.lm_head_w, m.mtp_head.next_hidden, m.mtp_head.logits_buf, step_dst, i32(bsz), i32(hidden_dim), i32(vocab_size), eps, m.streams.compute)
		if rc != 0 {
			return error('es_mtp_draft_step failed at step ${s}: rc=${rc}')
		}
		if m.mtp_head.draft_tok_buf != unsafe { nil } {
			wrote_drafts = true
		}
		cur_hidden = m.mtp_head.next_hidden
	}
	if use_pinned_meta && meta_half >= 0 {
		m.release_step_meta_pinned(meta_half)
	}

	if !dry_run && is_full_mtp {
		rt.set_mtp_last_draft_steps(slot, num_drafts)
	}
	if !dry_run && wrote_drafts && m.mtp_head.draft_tok_buf != unsafe { nil } {
		total_toks := num_drafts * bsz
		d2h_bytes := u64(total_toks) * 4
		if d2h_bytes > 0 && cuda.is_cuda_enabled() {
			if m.pinned.sample_out_pinned == unsafe { nil } || m.pinned.sample_out_cap < d2h_bytes {
				cap_b := if d2h_bytes < u64(64) { u64(64) } else { d2h_bytes }
				new_sout := cuda.malloc_host_pinned(cap_b)!
				if m.pinned.sample_out_pinned != unsafe { nil } {
					rc_so_sy := cuda.stream_synchronize(m.streams.compute)
					if rc_so_sy != 0 {
						cuda.free_host_pinned(new_sout)
						return error('stream_synchronize(sample_out_pinned grow) failed: rc=${rc_so_sy}')
					}
					cuda.free_host_pinned(m.pinned.sample_out_pinned)
				}
				m.pinned.sample_out_pinned = new_sout
				m.pinned.sample_out_cap = cap_b
			}
			cuda.memcpy_async(m.pinned.sample_out_pinned, voidptr(m.mtp_head.draft_tok_buf), d2h_bytes, cuda.cuda_memcpy_device_to_host, m.streams.compute)
			cuda.stream_synchronize(m.streams.compute)
			pinned_toks := unsafe { &i32(m.pinned.sample_out_pinned) }
			for i := 0; i < total_toks; i++ {
				drafts[i] = unsafe { pinned_toks[i] }
			}
		} else if d2h_bytes > 0 {
			m.streams.dma_d2h_sync(drafts.data, voidptr(m.mtp_head.draft_tok_buf), d2h_bytes)
		}
		for si, dt in drafts {
			if dt < 0 {
				return error('qwen4_mtp: invalid argmax sentinel token ${dt} (all-NaN logits at draft idx ${si})')
			}
		}
		if bsz == 1 && m.cfg.spec_adapt_k && m.ensure_spec_bucket_buffers() && drafts.len > 0 {
			rc_sb := cuda.spec_select_bucket_dev(m.ptrs.d_spec_bucket, m.ptrs.d_spec_conf, drafts.len, rt.dflash.confidence_thresh, voidptr(m.streams.compute))
			if rc_sb != 0 {
				return error('qwen4_mtp.v: spec_select_bucket_dev failed: rc=${rc_sb}')
			}
		}
		// Argmax-only MTP draft steps (gemv_exl3_argmax_f16 / draft_lm_head_32k_argmax_v2)
		// and sample_top_k_p(..., nil, ...) do not materialize per-step draft logits,
		// probabilities, or sum_sq_probs. Pass empty probability slices so propose_block
		// bypasses causal_confidence_trim and leaves draft width honestly untrimmed
		// (never driven by fabricated decaying constants).
		if bsz == 1 && rt.dflash.loaded && drafts.len > 1 {
			mut cand := []u32{cap: drafts.len}
			for t in drafts {
				cand << u32(t)
			}
			kept_toks, _ := rt.dflash.propose_block(cand, []f32{}, []f32{})
			if kept_toks.len > 0 && kept_toks.len < drafts.len {
				mut trimmed := []i32{cap: kept_toks.len}
				for kt in kept_toks {
					trimmed << i32(kt)
				}
				drafts = trimmed.clone()
			}
		}
	}

	return infra.MtpDraftResult{
		draft_tokens: drafts
		steps_run:    num_drafts
		trace_ops:    trace
	}
}
