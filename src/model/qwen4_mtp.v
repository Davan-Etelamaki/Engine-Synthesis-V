module model

import cuda
import math
import os
import sync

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
	return MtpWindow{
		max_ctx: if max_ctx > 0 { max_ctx } else { 32768 }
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

pub fn (mut w MtpWindow) reset() {
	w.pos_base = 0
}

struct MtpHotBlocksCache {
mut:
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

struct MtpPopPinnedSlot {
mut:
	ptr voidptr
	cap u64
}

struct MtpPopPinnedPool {
mut:
	slots [2]MtpPopPinnedSlot
	next  int
}

fn mtp_parse_hot_blocks_env() int {
	raw := os.getenv('EXL3_MTP_HOT_BLOCKS').trim_space()
	if raw.len == 0 {
		return 0
	}
	v := raw.int()
	if v <= 0 {
		return 0
	}
	return v
}

// Build and cache the device u16 block shortlist for MTP lm_head argmax.
// Each block covers 128 contiguous vocab IDs. Defaults to 0 (full vocab scan)
// because Qwen4's 248k vocab spreads common English/code tokens across the full
// range (including >32k and >151k). Set EXL3_MTP_HOT_BLOCKS=<N> to opt into a
// prefix shortlist plus special-token blocks.
fn (mut m Qwen4ExpModel) ensure_mtp_hot_blocks(vocab_size int) (&u16, int) {
	if !cuda.is_cuda_enabled() || vocab_size <= 0 || (vocab_size & 127) != 0 {
		return unsafe { &u16(nil) }, 0
	}
	total_blocks := vocab_size >> 7
	eos_id := m.manifest.cfg.eos_token_id
	mut cache := &m.mtp_hot_cache
	if cache.initialized && cache.vocab_size == vocab_size && cache.eos_token_id == eos_id {
		return cache.d_hot_blocks, cache.num_hot
	}
	if cache.d_hot_blocks != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		cuda.free_device(voidptr(cache.d_hot_blocks))
		cache.d_hot_blocks = unsafe { nil }
		cache.num_hot = 0
	}
	cache.initialized = true
	cache.vocab_size = vocab_size
	cache.eos_token_id = eos_id

	base_blocks := mtp_parse_hot_blocks_env()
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
	tail_start := if 1937 < total_blocks { 1937 } else if total_blocks >= 3 { total_blocks - 3 } else { 0 }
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

fn (mut m Qwen4ExpModel) ensure_mtp_dynamic_shortlist(hidden_dim int, vocab_size int) (&u16, int, bool) {
	if !cuda.is_cuda_enabled() || vocab_size <= 0 || (vocab_size & 127) != 0 || hidden_dim <= 0
		|| !m.act.lm_head_exl3 || m.act.lm_head_w == unsafe { nil } {
		return unsafe { &u16(nil) }, 0, false
	}
	total_blocks := vocab_size >> 7
	req_blocks := m.cfg.mtp_shortlist_blocks
	mut cache := &m.mtp_hot_cache
	if req_blocks != cache.cached_shortlist_blocks {
		if m.mtp_head.step_graph != unsafe { nil } || m.mtp_head.step_exec != unsafe { nil } {
			cuda.stream_synchronize(m.streams.compute)
			cuda.graph_destroy_pair(m.mtp_head.step_graph, m.mtp_head.step_exec)
			m.mtp_head.step_graph = unsafe { nil }
			m.mtp_head.step_exec = unsafe { nil }
			m.mtp_head.step_graph_captured = false
			cache.step_graph_warmed = false
		}
		cache.cached_shortlist_blocks = req_blocks
	}
	if req_blocks <= 0 || req_blocks >= total_blocks {
		return unsafe { &u16(nil) }, 0, false
	}
	if cache.d_block_proto == unsafe { nil } || cache.lm_head_w != m.act.lm_head_w
		|| cache.vocab_size != vocab_size {
		if cache.d_block_proto != unsafe { nil } {
			cuda.stream_synchronize(m.streams.compute)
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
		rc_bp := cuda.mtp_build_block_prototypes_exl3_f16(
			m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh,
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
		tail_start := if 1937 < total_blocks { 1937 } else if total_blocks >= 3 { total_blocks - 3 } else { 0 }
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

fn (mut m Qwen4ExpModel) ensure_slot_supp_arrays(slot int) {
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
pub fn (mut m Qwen4ExpModel) record_slot_supp_tokens(slot int, toks []u32) {
	if slot < 0 || toks.len == 0 {
		return
	}
	m.ensure_slot_supp_arrays(slot)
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
fn (mut m Qwen4ExpModel) sync_slot_supp_blocks_dev(slot int) (&i32, &i32) {
	if slot < 0 || !cuda.is_cuda_enabled() || m.device_arena.dry_run {
		return unsafe { &i32(nil) }, unsafe { &i32(nil) }
	}
	m.ensure_slot_supp_arrays(slot)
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
			m.stage_aux_h2d_async(voidptr(m.mtp_head.d_supp_blocks_active), m.mtp_head.supp_ids_host[slot].data, u64(n) * 4) or {}
		}
		n_arr := [i32(n)]
		m.stage_aux_h2d_async(voidptr(m.mtp_head.d_num_supp_blocks), n_arr.data, 4) or {}
		m.mtp_head.supp_dirty[slot] = false
		m.mtp_head.supp_active_slot = slot
		m.mtp_head.supp_active_count = n
	}
	return m.mtp_head.d_supp_blocks_active, m.mtp_head.d_num_supp_blocks
}

fn (mut m Qwen4ExpModel) ensure_draft_lm32k(hidden_dim int, vocab_size int) bool {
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
		reason := if !exl3 { 'not_exl3' } else if free_b <= need + draft_lm32k_vram_floor_bytes { 'low_vram' } else { 'bad_dims' }
		println('[draft_lm32k] active=false reason=${reason} free_mb=${free_mb} need_mb=${need_mb} lm_head_exl3=${exl3}')
		return false
	}
	w_ptr := cuda.malloc_device(w_bytes) or { println('[draft_lm32k] active=false reason=malloc_w free_mb=${free_mb} need_mb=${need_mb} lm_head_exl3=${exl3}'); return false }
	sc_ptr := cuda.malloc_device(sc_bytes) or { cuda.free_device(w_ptr); println('[draft_lm32k] active=false reason=malloc_sc free_mb=${free_mb} need_mb=${need_mb} lm_head_exl3=${exl3}'); return false }
	id_ptr := cuda.malloc_device(id_bytes) or { cuda.free_device(sc_ptr); cuda.free_device(w_ptr); println('[draft_lm32k] active=false reason=malloc_id free_mb=${free_mb} need_mb=${need_mb} lm_head_exl3=${exl3}'); return false }
	rc := cuda.build_draft_lm_head_32k_exl3(m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh,
		unsafe { &i8(w_ptr) }, sc_ptr, unsafe { &i32(id_ptr) }, i32(hidden_dim), i32(vocab_size),
		i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb), i32(draft_n), m.streams.compute)
	if rc != 0 {
		cuda.free_device(id_ptr); cuda.free_device(sc_ptr); cuda.free_device(w_ptr)
		println('[draft_lm32k] active=false reason=build_rc_${rc} free_mb=${free_mb} need_mb=${need_mb} lm_head_exl3=${exl3}')
		return false
	}
	m.mtp_head.draft_lm32k_w_i8, m.mtp_head.draft_lm32k_sc_f16, m.mtp_head.draft_lm32k_ids = unsafe { &i8(w_ptr) }, sc_ptr, unsafe { &i32(id_ptr) }
	m.mtp_head.draft_lm32k_n, m.mtp_head.draft_lm32k_lm_w = draft_n, m.act.lm_head_w
	println('[draft_lm32k] active=true reason=ok free_mb=${free_mb} need_mb=${need_mb} lm_head_exl3=${exl3}')
	return true
}

fn (mut m Qwen4ExpModel) mirror_mtp_sealkv_if_pending() ! {
	if !m.cfg.sealkv_enabled || !m.kv_bufs.mirror_pending || !m.mtp_head.active
		|| !cuda.is_cuda_enabled() || m.kv_bufs.sealkv_fp16 == unsafe { nil }
		|| m.kv_bufs.layer_sk_stride == 0 || m.kv_bufs.mirror_phys < 0 {
		return
	}
	ki := m.mtp_head.kv_layer_idx
	if ki < 0 || ki >= m.kv_bufs.kv_num_layers {
		return
	}
	num_kv_heads := if m.manifest.cfg.num_key_value_heads > 0 { m.manifest.cfg.num_key_value_heads } else { 4 }
	head_dim := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	mk_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + u64(ki) * m.kv_bufs.layer_k_stride) }
	mk_scales := unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + u64(ki) * m.kv_bufs.layer_ks_stride) }
	mk_mean := unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + u64(ki) * m.kv_bufs.layer_km_stride) }
	mv_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + u64(ki) * m.kv_bufs.layer_v_stride) }
	mv_scales := unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + u64(ki) * m.kv_bufs.layer_vs_stride) }
	mk_fp16 := unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + u64(ki) * m.kv_bufs.layer_sk_stride) }
	desc_val := C.EsGraphDesc{
		active_rows: 1
		bucket_rows: 1
	}
	rc_mp := cuda.nvfp4_mirror_page(mk_nvfp4, mk_scales, mk_mean, mv_nvfp4, mv_scales, mk_fp16, &desc_val, i32(m.kv_bufs.mirror_page), i32(m.kv_bufs.mirror_phys), i32(m.kv_bufs.mirror_slot), i32(num_kv_heads), i32(head_dim), i32(ps), m.streams.compute)
	if rc_mp != 0 {
		return error('mtp sealkv frontier mirror failed (kv layer ${ki}): rc=${rc_mp}')
	}
	m.kv_bufs.mirror_pending = false
}

fn (m &Qwen4ExpModel) mtp_kv_len(slot int) int {
	if slot >= 0 && slot < m.mtp_head.kv_len.len {
		return m.mtp_head.kv_len[slot]
	}
	return 0
}

fn (mut m Qwen4ExpModel) set_mtp_kv_len(slot int, val int) {
	if slot < 0 {
		return
	}
	for m.mtp_head.kv_len.len <= slot {
		m.mtp_head.kv_len << 0
	}
	m.mtp_head.kv_len[slot] = val
}

fn (m &Qwen4ExpModel) mtp_last_draft_steps(slot int) int {
	if slot >= 0 && slot < m.mtp_head.last_draft_steps.len {
		return m.mtp_head.last_draft_steps[slot]
	}
	return 0
}

fn (mut m Qwen4ExpModel) set_mtp_last_draft_steps(slot int, val int) {
	if slot < 0 {
		return
	}
	for m.mtp_head.last_draft_steps.len <= slot {
		m.mtp_head.last_draft_steps << 0
	}
	m.mtp_head.last_draft_steps[slot] = val
}

fn abort_mtp_capture(stream cuda.Stream) {
	mut gr := cuda.Graph(unsafe { nil })
	mut ex := cuda.GraphExec(unsafe { nil })
	if cuda.stream_end_capture_and_instantiate(stream, &gr, &ex) == 0 {
		cuda.graph_destroy_pair(gr, ex)
	}
}

pub fn (mut m Qwen4ExpModel) forward_mtp_draft(hidden_ptr voidptr, prev_tokens []u32, num_drafts int, dry_run bool, base_pos_opt ...int) !MtpDraftResult {
	if num_drafts <= 0 {
		return MtpDraftResult{}
	}
	base_pos := if base_pos_opt.len > 0 && base_pos_opt[0] >= 0 { base_pos_opt[0] } else { 0 }
	slot := if base_pos_opt.len > 1 && base_pos_opt[1] >= 0 { base_pos_opt[1] } else { 0 }
	cur_kv_len := m.mtp_kv_len(slot)
	bsz := if prev_tokens.len > 0 { prev_tokens.len } else { 1 }
	hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
	num_q_heads := if m.manifest.cfg.num_attention_heads > 0 { m.manifest.cfg.num_attention_heads } else { 16 }
	num_kv_heads := if m.manifest.cfg.num_key_value_heads > 0 { m.manifest.cfg.num_key_value_heads } else { 4 }
	head_dim := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	rotary_dim := if m.manifest.cfg.rotary_dim > 0 { m.manifest.cfg.rotary_dim } else { head_dim }
	moe_inter_dim := if m.manifest.cfg.moe_intermediate_size > 0 { m.manifest.cfg.moe_intermediate_size } else { 640 }
	shared_inter_dim := if m.manifest.cfg.shared_expert_intermediate_size > 0 { m.manifest.cfg.shared_expert_intermediate_size } else { moe_inter_dim }
	num_experts := if m.manifest.cfg.num_experts > 0 { m.manifest.cfg.num_experts } else { 512 }
	top_k := if m.manifest.cfg.num_experts_per_tok > 0 { m.manifest.cfg.num_experts_per_tok } else { 10 }
	vocab_size := if m.manifest.cfg.vocab_size > 0 { m.manifest.cfg.vocab_size } else { 248320 }
	eps := if m.manifest.cfg.rms_norm_eps > 0 { m.manifest.cfg.rms_norm_eps } else { f32(1e-6) }
	orig_max := if m.manifest.cfg.original_max_position_embeddings > 0 { m.manifest.cfg.original_max_position_embeddings } else if m.manifest.cfg.max_position_embeddings > 0 { m.manifest.cfg.max_position_embeddings } else { 32768 }
	theta := if m.manifest.cfg.rope_theta > 1.0 { m.manifest.cfg.rope_theta } else { f32(10000000.0) }
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
	hc_lowrank := if m.manifest.cfg.hc_lowrank > 0 { m.manifest.cfg.hc_lowrank } else { 320 }
	prune := if m.cfg.moe_conf_topk { m.cfg.moe_conf_thresh } else { f32(0.0) }

	mut drafts := []i32{len: num_drafts * bsz}
	mut trace := []string{cap: num_drafts}
	mut cur_hidden := voidptr(unsafe { hidden_ptr })
	mut cur_toks := []i32{len: bsz}
	for b := 0; b < bsz; b++ {
		cur_toks[b] = if b < prev_tokens.len { i32(prev_tokens[b]) } else { i32(0) }
	}

	gkey := cuda.GraphBucketKey{
		bucket_rows:   m.graph_runner.select_bucket(bsz)
		max_seq_pages: m.graph_runner.max_seq_pages
	}
	mut desc_val := C.EsGraphDesc{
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
		m.mirror_mtp_sealkv_if_pending()!
		if bsz == 1 && m.cfg.draft_lm_32k_enabled {
			use_draft_32k = m.ensure_draft_lm32k(hidden_dim, vocab_size)
			if use_draft_32k {
				d_supp_ptr, d_num_supp_ptr = m.sync_slot_supp_blocks_dev(slot)
			}
		}
		if m.mtp_head.step_graph_captured && m.mtp_head.step_graph_draft32k != use_draft_32k {
			cuda.stream_synchronize(m.streams.compute)
			cuda.graph_destroy_pair(m.mtp_head.step_graph, m.mtp_head.step_exec)
			m.mtp_head.step_graph = unsafe { nil }
			m.mtp_head.step_exec = unsafe { nil }
			m.mtp_head.step_graph_captured = false
			m.mtp_hot_cache.step_graph_warmed = false
		}
		if !use_draft_32k {
			dyn_hot, dyn_n, dyn_ok := m.ensure_mtp_dynamic_shortlist(hidden_dim, vocab_size)
			if dyn_ok {
				d_hot_blocks = dyn_hot
				num_hot_blocks = dyn_n
				use_dyn_shortlist = true
			} else {
				d_hot_blocks, num_hot_blocks = m.ensure_mtp_hot_blocks(vocab_size)
			}
		}
	}

	grouped_pfh := m.mtp_head.pre_fc_norm_hidden_len > 0 && m.mtp_head.pre_fc_norm_hidden_len == hc_mult * hidden_dim && m.mtp_head.streams_f32 != unsafe { nil } && m.mtp_head.normed_streams_f16 != unsafe { nil } && m.mtp_head.pre_fc_norm_hidden_w != unsafe { nil }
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
	mut mtp_win := new_mtp_window(slot_max_kv)
	effective_kv_base, _ := if slot_max_kv > 0 {
		mtp_win.reanchor_for_prompt(cur_kv_len, num_drafts)
	} else {
		cur_kv_len, false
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
	mut mtp_graph_disabled := false
	defer {
		if mtp_capture_active {
			abort_mtp_capture(m.streams.compute)
		}
		if mtp_capture_locked && m.graph_runner.capture_mu != unsafe { nil } {
			mtp_capture_locked = false
			m.graph_runner.capture_mu.unlock()
		}
	}
	for s := 0; s < num_drafts; s++ {
		if dry_run {
			trace << 'mtp_step=${s}:es_mtp_draft_step(bsz=${bsz},dim=${hidden_dim},vocab=${vocab_size})'
			continue
		}
		if !m.mtp_head.active {
			return error('MTP draft head not active')
		}
		if is_full_mtp {
			m.tap_stage('mtp${s}:in', cur_hidden, bsz, hidden_dim, false)!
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
			use_mtp_argmax := bsz == 1 && m.act.lm_head_w != unsafe { nil } && m.act.lm_head_exl3 && (vocab_size & 127) == 0 && (hidden_dim & 15) == 0 && m.tap_dir.len == 0
			can_mtp_graph := !mtp_graph_disabled && (grouped_pfh || (m.mtp_head.streams_f32 != unsafe { nil } && m.mtp_head.next_hidden != unsafe { nil })) && use_mtp_argmax && cuda.is_cuda_enabled() && !m.prof.active && m.cfg.graph_buckets.len > 0 && m.mtp_head.draft_tok_buf != unsafe { nil }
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
			mut capturing_mtp := can_mtp_graph && !m.mtp_head.step_graph_captured && m.mtp_hot_cache.step_graph_warmed
			if capturing_mtp {
				if m.graph_runner.capture_mu == unsafe { nil } { m.graph_runner.capture_mu = sync.new_mutex() }
				m.graph_runner.capture_mu.lock()
				mtp_capture_locked = true
				if m.mtp_head.step_graph_captured {
					capturing_mtp = false
					mtp_capture_locked = false
					m.graph_runner.capture_mu.unlock()
				} else {
					if m.graph_runner.aux_stream != unsafe { nil } { cuda.stream_synchronize(m.graph_runner.aux_stream) }
					if m.graph_runner.dma_stream != unsafe { nil } { cuda.stream_synchronize(m.graph_runner.dma_stream) }
					if cuda.stream_begin_capture(m.streams.compute) != 0 {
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
			rc_fe := m.run_linear(m.act.normed, m.mtp_head.fc_embed_lin, m.mtp_head.tok_emb_buf, bsz, hidden_dim, hidden_dim)
			if rc_fe != 0 {
				return error('mtp fc_embedding failed: rc=${rc_fe}')
			}

			// 2. Collapse mtp_streams_f32 (or trunk stream tap) -> pre_fc_norm_hidden -> fc_hidden -> expand + add fc_embedding
			if grouped_pfh {
				rc_ng := cuda.rmsnorm_grouped_f32_f16(m.mtp_head.streams_f32, m.mtp_head.pre_fc_norm_hidden_w, m.mtp_head.normed_streams_f16, i32(bsz * hc_mult), i32(hc_mult), i32(hidden_dim), eps, 1, m.streams.compute)
				if rc_ng != 0 {
					return error('mtp grouped pre_fc_norm_hidden failed: rc=${rc_ng}')
				}
				rc_fh_g := m.run_linear(m.mtp_head.normed_streams_f16, m.mtp_head.fc_hidden_lin, m.mtp_head.next_hidden, bsz * hc_mult, hidden_dim, hidden_dim)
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
				rc_fh := m.run_linear(m.act.normed, m.mtp_head.fc_hidden_lin, m.mtp_head.next_hidden, bsz, hidden_dim, hidden_dim)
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
			m.run_qsa_attention_step(lw, 'mtp.layers.0', false, m.mtp_head.kv_layer_idx, 0, slot, bsz, bsz, 1, cur_kv_len + s, base_pos + s, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, eps, theta, orig_max, sm_scale, 1, false, false, false, unsafe { &u16(nil) }, &desc_val, m.act.normed)!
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
			m.run_moe_exl3_block(lw, 'mtp.layers.0', bsz, hidden_dim, moe_inter_dim, shared_inter_dim, num_experts, top_k, prune, false)!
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
						cache := &m.mtp_hot_cache
						eff_pinned := if cache.num_pinned < num_hot_blocks { cache.num_pinned } else { num_hot_blocks }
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
						m.mtp_head.step_graph = gr
						m.mtp_head.step_exec = ex
						m.mtp_head.step_graph_captured = true
						m.mtp_head.step_graph_draft32k = use_draft_32k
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
						m.mtp_hot_cache.step_graph_warmed = true
					}
					if s + 1 < num_drafts {
						cuda.memcpy_async(voidptr(m.mtp_head.d_tok_buf), voidptr(step_dst), u64(bsz) * 4, cuda.cuda_memcpy_device_to_device, m.streams.compute)
					}
				}
				wrote_drafts = true
			} else if m.act.lm_head_w != unsafe { nil } && m.act.logits_f16 != unsafe { nil } && m.mtp_head.logits_buf != unsafe { nil } && m.mtp_head.draft_tok_buf != unsafe { nil } {
				lm_lin := LinearTensor{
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
					m.tap_stage('mtp${s}:hidden', m.mtp_head.next_hidden, bsz, hidden_dim, false)!
				}
				rc_lm := m.run_linear(m.mtp_head.next_hidden, lm_lin, m.act.logits_f16, bsz, hidden_dim, vocab_size)
				if rc_lm != 0 {
					return error('mtp lm_head failed: rc=${rc_lm}')
				}
				rc_cast := cuda.cast_f16_to_f32(m.act.logits_f16, m.mtp_head.logits_buf, i32(bsz * vocab_size), m.streams.compute)
				if rc_cast != 0 {
					return error('mtp cast_f16_to_f32 failed: rc=${rc_cast}')
				}
				if !dry_run {
					m.tap_stage('mtp${s}:logits', m.mtp_head.logits_buf, bsz, vocab_size, true)!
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
		m.set_mtp_last_draft_steps(slot, num_drafts)
	}
	if !dry_run && wrote_drafts && m.mtp_head.draft_tok_buf != unsafe { nil } {
		total_toks := num_drafts * bsz
		d2h_bytes := u64(total_toks) * 4
		if d2h_bytes > 0 && cuda.is_cuda_enabled() {
			if m.sample_out_pinned == unsafe { nil } || m.sample_out_cap < d2h_bytes {
				if m.sample_out_pinned != unsafe { nil } {
					cuda.stream_synchronize(m.streams.compute)
					cuda.free_host_pinned(m.sample_out_pinned)
				}
				cap_b := if d2h_bytes < u64(64) { u64(64) } else { d2h_bytes }
				m.sample_out_pinned = cuda.malloc_host_pinned(cap_b)!
				m.sample_out_cap = cap_b
			}
			cuda.memcpy_async(m.sample_out_pinned, voidptr(m.mtp_head.draft_tok_buf), d2h_bytes, cuda.cuda_memcpy_device_to_host, m.streams.compute)
			cuda.stream_synchronize(m.streams.compute)
			pinned_toks := unsafe { &i32(m.sample_out_pinned) }
			for i := 0; i < total_toks; i++ {
				drafts[i] = unsafe { pinned_toks[i] }
			}
		} else if d2h_bytes > 0 {
			m.streams.dma_d2h_sync(drafts.data, voidptr(m.mtp_head.draft_tok_buf), d2h_bytes)
		}
		if bsz == 1 && m.cfg.spec_adapt_k && m.ensure_spec_bucket_buffers() && drafts.len > 0 {
			_ = cuda.spec_select_bucket_dev(m.d_spec_bucket, m.d_spec_conf, drafts.len, m.dflash.confidence_thresh, voidptr(m.streams.compute))
		}
		if bsz == 1 && m.dflash.loaded && drafts.len > 1 {
			mut cand := []u32{cap: drafts.len}
			mut probs := []f32{len: drafts.len, init: f32(0.85)}
			mut sq := []f32{len: drafts.len, init: f32(0.75)}
			for t in drafts {
				cand << u32(if t >= 0 { t } else { 0 })
			}
			kept_toks, _ := m.dflash.propose_block(cand, probs, sq)
			if kept_toks.len > 0 && kept_toks.len < drafts.len {
				mut trimmed := []i32{cap: kept_toks.len}
				for kt in kept_toks {
					trimmed << i32(kt)
				}
				drafts = trimmed.clone()
			}
		}
	}

	return MtpDraftResult{
		draft_tokens: drafts
		steps_run:    num_drafts
		trace_ops:    trace
	}
}

fn (mut m Qwen4ExpModel) commit_mtp_kv(accepted int) {
	last_steps := m.mtp_last_draft_steps(0)
	if last_steps <= 0 {
		return
	}
	mut adv := 1 + accepted
	if adv < 1 {
		adv = 1
	}
	if adv > last_steps {
		adv = last_steps
	}
	m.set_mtp_kv_len(0, m.mtp_kv_len(0) + adv)
	m.set_mtp_last_draft_steps(0, 0)
}

pub fn (mut m Qwen4ExpModel) reset_mtp_kv(slot int) {
	if slot < 0 {
		return
	}
	m.set_mtp_kv_len(slot, 0)
	m.set_mtp_last_draft_steps(slot, 0)
}

pub fn (mut m Qwen4ExpModel) reset_dflash2_kv(slot int) {
	m.dflash.reset_dflash2_slot_meta(slot)
	if slot < 0 || !m.dflash_ready() || m.device_arena.dry_run || !cuda.is_cuda_enabled()
		|| !m.dflash.scratch_ready || slot >= m.dflash.ring_slots || m.dflash.ring_cap <= 0 {
		return
	}
	slot_bytes := u64(m.dflash.ring_cap) * u64(m.dflash.cfg.num_key_value_heads) * u64(m.dflash.cfg.head_dim) * 2
	if slot_bytes == 0 {
		return
	}
	off := u64(slot) * slot_bytes
	for li := 0; li < m.dflash.k_ring.len && li < m.dflash.v_ring.len; li++ {
		if m.dflash.k_ring[li] != unsafe { nil } {
			cuda.memset_async(unsafe { voidptr(u64(m.dflash.k_ring[li]) + off) }, 0, slot_bytes, m.streams.compute)
		}
		if m.dflash.v_ring[li] != unsafe { nil } {
			cuda.memset_async(unsafe { voidptr(u64(m.dflash.v_ring[li]) + off) }, 0, slot_bytes, m.streams.compute)
		}
	}
}

fn (mut m Qwen4ExpModel) run_mtp_kv_populate(slot int, token_ids []u32, positions []i32, block_table []i32, kv_start int, streams_src &f32, shift_by_one bool, prev_stream_ptr voidptr, dry_run bool) ! {
	n_toks := token_ids.len
	if n_toks <= 0 || dry_run || !cuda.is_cuda_enabled() || !m.mtp_head.active {
		return
	}
	if m.mtp_head.fc_hidden_lin.w == unsafe { nil } || m.mtp_head.fc_embed_lin.w == unsafe { nil }
		|| m.mtp_head.layer0.k_proj == unsafe { nil } || m.mtp_head.layer0.v_proj == unsafe { nil }
		|| m.mtp_head.streams_f32 == unsafe { nil } || m.mtp_head.d_tok_buf == unsafe { nil }
		|| m.mtp_head.tok_emb_buf == unsafe { nil } || m.act.embed_w == unsafe { nil }
		|| m.kv_bufs.k_nvfp4 == unsafe { nil } || m.kv_bufs.d_block_table == unsafe { nil } {
		return
	}
	hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
	num_q_heads := if m.manifest.cfg.num_attention_heads > 0 { m.manifest.cfg.num_attention_heads } else { 16 }
	num_kv_heads := if m.manifest.cfg.num_key_value_heads > 0 { m.manifest.cfg.num_key_value_heads } else { 4 }
	head_dim := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	rotary_dim := if m.manifest.cfg.rotary_dim > 0 { m.manifest.cfg.rotary_dim } else { head_dim }
	vocab_size := if m.manifest.cfg.vocab_size > 0 { m.manifest.cfg.vocab_size } else { 248320 }
	eps := if m.manifest.cfg.rms_norm_eps > 0 { m.manifest.cfg.rms_norm_eps } else { f32(1e-6) }
	orig_max := if m.manifest.cfg.original_max_position_embeddings > 0 { m.manifest.cfg.original_max_position_embeddings } else if m.manifest.cfg.max_position_embeddings > 0 { m.manifest.cfg.max_position_embeddings } else { 32768 }
	theta := if m.manifest.cfg.rope_theta > 1.0 { m.manifest.cfg.rope_theta } else { f32(10000000.0) }
	hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
	hc_lowrank := if m.manifest.cfg.hc_lowrank > 0 { m.manifest.cfg.hc_lowrank } else { 320 }
	kv_dim := num_kv_heads * head_dim
	row_bytes := u64(hc_mult) * u64(hidden_dim) * 4
	grouped_pfh := m.mtp_head.pre_fc_norm_hidden_len > 0 && m.mtp_head.pre_fc_norm_hidden_len == hc_mult * hidden_dim
		&& m.mtp_head.normed_streams_f16 != unsafe { nil } && m.mtp_head.pre_fc_norm_hidden_w != unsafe { nil }

	if m.mtp_head.kv_layer_idx < 0 || m.mtp_head.kv_layer_idx >= m.kv_bufs.kv_num_layers {
		return error('mtp kv_populate: kv_layer_idx ${m.mtp_head.kv_layer_idx} out of bounds (kv_num_layers=${m.kv_bufs.kv_num_layers})')
	}
	safe_kv_idx := m.mtp_head.kv_layer_idx
	lk_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + u64(safe_kv_idx) * m.kv_bufs.layer_k_stride) }
	lk_scales := unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + u64(safe_kv_idx) * m.kv_bufs.layer_ks_stride) }
	lk_mean := unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + u64(safe_kv_idx) * m.kv_bufs.layer_km_stride) }
	lv_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + u64(safe_kv_idx) * m.kv_bufs.layer_v_stride) }
	lv_scales := unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + u64(safe_kv_idx) * m.kv_bufs.layer_vs_stride) }
	mut l_sk := voidptr(0)
	if m.cfg.sealkv_enabled && m.kv_bufs.sealkv_fp16 != unsafe { nil } && m.kv_bufs.layer_sk_stride > 0
		&& m.kv_bufs.page_fp16_slot != unsafe { nil } {
		l_sk = unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + u64(safe_kv_idx) * m.kv_bufs.layer_sk_stride) }
	}
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }

	lw := m.mtp_head.layer0
	streams_cap_rows := if row_bytes > 0 { int((u64(4) * 1024 * 1024) / row_bytes) } else { 64 }
	normed_row_b := u64(hc_mult) * u64(hidden_dim) * 2
	normed_cap_rows := if normed_row_b > 0 { int((u64(4) * 1024 * 1024) / normed_row_b) } else { 64 }
	ones_max_rows := if hc_mult > 0 { 262144 / hc_mult } else { 64 }
	act_cap_rows := m.streams_row_capacity()
	mut max_chunk := 64
	if streams_cap_rows > 0 && streams_cap_rows < max_chunk {
		max_chunk = streams_cap_rows
	}
	if normed_cap_rows > 0 && normed_cap_rows < max_chunk {
		max_chunk = normed_cap_rows
	}
	if ones_max_rows > 0 && ones_max_rows < max_chunk {
		max_chunk = ones_max_rows
	}
	if act_cap_rows > 0 && act_cap_rows < max_chunk {
		max_chunk = act_cap_rows
	}
	if max_chunk < 1 {
		max_chunk = 1
	}
	num_chunks := (n_toks + max_chunk - 1) / max_chunk
	bt_off := 0
	slot_off := bt_off + block_table.len
	tok_off := slot_off + 1
	pos_off := tok_off + n_toks
	seq_off := pos_off + n_toks
	total_meta := seq_off + num_chunks
	need_meta_bytes := u64(total_meta) * 4

	mut use_pinned := false
	mut pin_i32 := unsafe { &i32(nil) }
	if need_meta_bytes > 0 {
		mut pool := &m.mtp_pop_pinned
		pidx := pool.next & 1
		pool.next = (pidx + 1) & 1
		if pool.slots[pidx].ptr == unsafe { nil } || pool.slots[pidx].cap < need_meta_bytes {
			if pool.slots[pidx].ptr != unsafe { nil } {
				cuda.stream_synchronize(m.streams.compute)
				cuda.free_host_pinned(pool.slots[pidx].ptr)
				pool.slots[pidx].ptr = unsafe { nil }
				pool.slots[pidx].cap = 0
			}
			cap_b := if need_meta_bytes < u64(4096) { u64(4096) } else { need_meta_bytes }
			if pb := cuda.malloc_host_pinned(cap_b) {
				pool.slots[pidx].ptr = pb
				pool.slots[pidx].cap = cap_b
			}
		}
		if pool.slots[pidx].ptr != unsafe { nil } && pool.slots[pidx].cap >= need_meta_bytes {
			pin_i32 = unsafe { &i32(pool.slots[pidx].ptr) }
			for i := 0; i < block_table.len; i++ {
				unsafe {
					pin_i32[bt_off + i] = block_table[i]
				}
			}
			unsafe {
				pin_i32[slot_off] = i32(slot)
			}
			for i := 0; i < n_toks; i++ {
				unsafe {
					pin_i32[tok_off + i] = i32(token_ids[i])
					pin_i32[pos_off + i] = if i < positions.len { positions[i] } else { i32(kv_start + i) }
				}
			}
			for ci := 0; ci < num_chunks; ci++ {
				unsafe {
					pin_i32[seq_off + ci] = i32(kv_start + ci * max_chunk)
				}
			}
			use_pinned = true
		}
	}

	if block_table.len > 0 {
		bt_src := if use_pinned { unsafe { voidptr(&pin_i32[bt_off]) } } else { block_table.data }
		cuda.memcpy_async(voidptr(m.kv_bufs.d_block_table), bt_src, u64(block_table.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		m.set_mtp_max_kv_slots(slot, block_table.len * ps)
	}
	slot_arr := [i32(slot)]
	if m.kv_bufs.d_slots != unsafe { nil } {
		slot_src := if use_pinned { unsafe { voidptr(&pin_i32[slot_off]) } } else { slot_arr.data }
		cuda.memcpy_async(voidptr(m.kv_bufs.d_slots), slot_src, 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
	}

	mut tok_i32 := []i32{}
	mut pos_i32 := []i32{}
	mut seq_arr := [i32(0)]
	if !use_pinned {
		tok_i32 = []i32{len: max_chunk}
		pos_i32 = []i32{len: max_chunk}
	}

	mut chunk_idx := 0
	for c0 := 0; c0 < n_toks; c0 += max_chunk {
		c1 := if c0 + max_chunk < n_toks { c0 + max_chunk } else { n_toks }
		n := c1 - c0
		if streams_src != unsafe { nil } {
			if shift_by_one {
				if c0 == 0 {
					if prev_stream_ptr != unsafe { nil } {
						cuda.memcpy_async(voidptr(m.mtp_head.streams_f32), prev_stream_ptr, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
					} else {
						cuda.memset_async(voidptr(m.mtp_head.streams_f32), 0, row_bytes, m.streams.compute)
					}
					if n > 1 {
						dst_rest := unsafe { voidptr(u64(m.mtp_head.streams_f32) + row_bytes) }
						cuda.memcpy_async(dst_rest, voidptr(streams_src), u64(n - 1) * row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
					}
				} else {
					src_ptr := unsafe { voidptr(u64(streams_src) + u64(c0 - 1) * row_bytes) }
					cuda.memcpy_async(voidptr(m.mtp_head.streams_f32), src_ptr, u64(n) * row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
				}
			} else {
				src_ptr := unsafe { voidptr(u64(streams_src) + u64(c0) * row_bytes) }
				cuda.memcpy_async(voidptr(m.mtp_head.streams_f32), src_ptr, u64(n) * row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			}
		} else {
			cuda.memset_async(voidptr(m.mtp_head.streams_f32), 0, u64(n) * row_bytes, m.streams.compute)
		}

		mut tok_src := voidptr(0)
		mut pos_src := voidptr(0)
		mut seq_src := voidptr(0)
		if use_pinned {
			tok_src = unsafe { voidptr(&pin_i32[tok_off + c0]) }
			pos_src = unsafe { voidptr(&pin_i32[pos_off + c0]) }
			seq_src = unsafe { voidptr(&pin_i32[seq_off + chunk_idx]) }
		} else {
			for j := 0; j < n; j++ {
				tok_i32[j] = i32(token_ids[c0 + j])
				pos_i32[j] = if c0 + j < positions.len { positions[c0 + j] } else { i32(kv_start + c0 + j) }
			}
			seq_arr[0] = i32(kv_start + c0)
			tok_src = tok_i32.data
			pos_src = pos_i32.data
			seq_src = seq_arr.data
		}
		cuda.memcpy_async(voidptr(m.mtp_head.d_tok_buf), tok_src, u64(n) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		if m.kv_bufs.d_positions != unsafe { nil } {
			cuda.memcpy_async(voidptr(m.kv_bufs.d_positions), pos_src, u64(n) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		}
		if m.kv_bufs.d_seqlens != unsafe { nil } {
			cuda.memcpy_async(voidptr(m.kv_bufs.d_seqlens), seq_src, 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		}

		rc_emb := cuda.embed_lookup_f16(m.mtp_head.d_tok_buf, m.act.embed_w, m.mtp_head.tok_emb_buf, i32(n), i32(hidden_dim), i32(vocab_size), m.streams.compute)
		if rc_emb != 0 {
			return error('mtp kv_populate embed_lookup_f16 failed: rc=${rc_emb}')
		}
		if m.mtp_head.pre_fc_norm_embed_w != unsafe { nil } {
			rc_ne := cuda.rmsnorm_f16(m.mtp_head.tok_emb_buf, m.mtp_head.pre_fc_norm_embed_w, unsafe { nil }, m.act.normed, i32(n), i32(hidden_dim), eps, 0, 1, m.streams.compute)
			if rc_ne != 0 {
				return error('mtp kv_populate pre_fc_norm_embedding failed: rc=${rc_ne}')
			}
		} else {
			cuda.memcpy_async(m.act.normed, m.mtp_head.tok_emb_buf, u64(n) * u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		}
		rc_fe := m.run_linear(m.act.normed, m.mtp_head.fc_embed_lin, m.mtp_head.tok_emb_buf, n, hidden_dim, hidden_dim)
		if rc_fe != 0 {
			return error('mtp kv_populate fc_embedding failed: rc=${rc_fe}')
		}
		if grouped_pfh {
			rc_ng := cuda.rmsnorm_grouped_f32_f16(m.mtp_head.streams_f32, m.mtp_head.pre_fc_norm_hidden_w, m.mtp_head.normed_streams_f16, i32(n * hc_mult), i32(hc_mult), i32(hidden_dim), eps, 1, m.streams.compute)
			if rc_ng != 0 {
				return error('mtp kv_populate grouped pre_fc_norm_hidden failed: rc=${rc_ng}')
			}
			rc_fh_g := m.run_linear(m.mtp_head.normed_streams_f16, m.mtp_head.fc_hidden_lin, m.mtp_head.next_hidden, n * hc_mult, hidden_dim, hidden_dim)
			if rc_fh_g != 0 {
				return error('mtp kv_populate grouped fc_hidden failed: rc=${rc_fh_g}')
			}
			rc_ct := cuda.cast_f16_to_f32(m.mtp_head.next_hidden, m.mtp_head.streams_f32, i32(n * hc_mult * hidden_dim), m.streams.compute)
			if rc_ct != 0 {
				return error('mtp kv_populate grouped fc cast failed: rc=${rc_ct}')
			}
			rc_add_g := cuda.gr_apply_f32(m.mtp_head.streams_f32, m.mtp_head.tok_emb_buf, m.mtp_head.ones_f32, i32(n), i32(hidden_dim), i32(hc_mult), m.streams.compute)
			if rc_add_g != 0 {
				return error('mtp kv_populate grouped stream embed add failed: rc=${rc_add_g}')
			}
		} else {
			if m.mtp_head.mixer_hc_norm_w != unsafe { nil } {
				rc_col := cuda.hc_collapse_f16(m.mtp_head.streams_f32, m.mtp_head.mixer_hc_norm_w, m.mtp_head.mixer_hc_down_w, m.mtp_head.mixer_hc_up_w, eps, m.act.residual, i32(n), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				if rc_col != 0 {
					return error('mtp kv_populate hc_collapse_f16 failed: rc=${rc_col}')
				}
			}
			if m.mtp_head.pre_fc_norm_hidden_w != unsafe { nil } {
				rc_nh := cuda.rmsnorm_f16(m.act.residual, m.mtp_head.pre_fc_norm_hidden_w, unsafe { nil }, m.act.normed, i32(n), i32(hidden_dim), eps, 0, 1, m.streams.compute)
				if rc_nh != 0 {
					return error('mtp kv_populate pre_fc_norm_hidden failed: rc=${rc_nh}')
				}
			} else {
				cuda.memcpy_async(m.act.normed, m.act.residual, u64(n) * u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			}
			rc_fh := m.run_linear(m.act.normed, m.mtp_head.fc_hidden_lin, m.mtp_head.next_hidden, n, hidden_dim, hidden_dim)
			if rc_fh != 0 {
				return error('mtp kv_populate fc_hidden failed: rc=${rc_fh}')
			}
			rc_ex := cuda.hc_expand_f32(m.mtp_head.next_hidden, m.mtp_head.streams_f32, i32(n), i32(hidden_dim), i32(hc_mult), m.streams.compute)
			if rc_ex != 0 {
				return error('mtp kv_populate hc_expand_f32 failed: rc=${rc_ex}')
			}
			rc_add_e := cuda.gr_apply_f32(m.mtp_head.streams_f32, m.mtp_head.tok_emb_buf, m.mtp_head.ones_f32, i32(n), i32(hidden_dim), i32(hc_mult), m.streams.compute)
			if rc_add_e != 0 {
				return error('mtp kv_populate stream embed add failed: rc=${rc_add_e}')
			}
		}

		if lw.attn_hc_norm_w != unsafe { nil } {
			rc_gm := if m.cfg.hc_int8 && n <= 15 && lw.attn_hc_down_i8 != unsafe { nil } && lw.attn_hc_up_i8 != unsafe { nil } && lw.attn_hc_inject_i8 != unsafe { nil } {
				cuda.gr_mix_int8_f32(m.mtp_head.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_i8, lw.attn_hc_down_sc, lw.attn_hc_up_i8, lw.attn_hc_up_sc, lw.attn_hc_inject_i8, lw.attn_hc_inject_sc, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(n), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
			} else {
				cuda.gr_mix_f32(m.mtp_head.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, lw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(n), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
			}
			if rc_gm != 0 {
				return error('mtp kv_populate attn gr_mix failed: rc=${rc_gm}')
			}
		}
		rc_k := m.run_linear(m.act.normed, lw.k_lin, m.act.k_buf, n, hidden_dim, kv_dim)
		if rc_k != 0 {
			return error('mtp kv_populate k_proj failed: rc=${rc_k}')
		}
		rc_v := m.run_linear(m.act.normed, lw.v_lin, m.act.v_buf, n, hidden_dim, kv_dim)
		if rc_v != 0 {
			return error('mtp kv_populate v_proj failed: rc=${rc_v}')
		}
		if lw.k_norm_w != unsafe { nil } {
			rc_kn := cuda.rmsnorm_per_head_f16(m.act.k_buf, lw.k_norm_w, i32(n), i32(num_kv_heads), i32(head_dim), eps, 1, m.streams.compute)
			if rc_kn != 0 {
				return error('mtp kv_populate k_norm failed: rc=${rc_kn}')
			}
		}
		rc_rope := cuda.rope_yarn_f16(m.act.q_buf, m.act.k_buf, m.kv_bufs.d_positions, i32(n), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(rotary_dim), theta, m.yarn_fac, 1.0, 32.0, 1.0, i32(orig_max), m.streams.compute)
		if rc_rope != 0 {
			return error('mtp kv_populate rope_yarn_f16 failed: rc=${rc_rope}')
		}
		desc_val := C.EsGraphDesc{
			active_rows:     1
			bucket_rows:     1
			max_seq_pages:   i32(if m.graph_runner.max_seq_pages > 0 { m.graph_runner.max_seq_pages } else { block_table.len })
			extra_tokens:    i32(n)
			d_cache_seqlens: m.kv_bufs.d_seqlens
			d_block_table:   m.kv_bufs.d_block_table
			d_row_ids:       m.kv_bufs.d_slots
		}
		rc_kva := cuda.kv_append_nvfp4(m.act.k_buf, m.act.v_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, &desc_val, i32(num_kv_heads), i32(head_dim), i32(ps), m.streams.compute)
		if rc_kva != 0 {
			return error('mtp kv_populate kv_append_nvfp4 failed: rc=${rc_kva}')
		}
		if l_sk != unsafe { nil } {
			cuda.kv_append_fp16(m.act.k_buf, m.act.v_buf, l_sk, m.kv_bufs.page_fp16_slot, &desc_val, i32(num_kv_heads), i32(head_dim), i32(ps), m.streams.compute)
		}
		if !use_pinned {
			cuda.stream_synchronize(m.streams.compute)
		}
		chunk_idx++
	}
}

pub fn (mut m Qwen4ExpModel) prefill_mtp_kv(slot int, token_ids []u32, positions []i32, block_table []i32, start_pos int, dry_run bool) ! {
	if slot < 0 || token_ids.len == 0 || !m.mtp_head.active {
		return
	}
	if dry_run || !cuda.is_cuda_enabled() {
		m.set_mtp_kv_len(slot, start_pos + token_ids.len)
		return
	}
	hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
	hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
	row_bytes := u64(hc_mult) * u64(hidden_dim) * 4
	eff_toks := if m.act.last_prefill_rows > 0 && m.act.last_prefill_rows < token_ids.len {
		token_ids[token_ids.len - m.act.last_prefill_rows..]
	} else {
		token_ids
	}
	eff_pos := if eff_toks.len < token_ids.len && positions.len >= token_ids.len {
		positions[positions.len - eff_toks.len..]
	} else {
		positions
	}
	eff_start := start_pos + (token_ids.len - eff_toks.len)
	for m.mtp_head.prev_trunk_streams.len <= slot {
		m.mtp_head.prev_trunk_streams << voidptr(unsafe { nil })
	}
	prev_ptr := if eff_start > 0 { m.mtp_head.prev_trunk_streams[slot] } else { unsafe { nil } }
	m.run_mtp_kv_populate(slot, eff_toks, eff_pos, block_table, eff_start, m.hc_slots.streams_f32, true, prev_ptr, dry_run)!
	// Save the last trunk streams_f32 row for the next prefill chunk (if chunked prefill continues).
	if m.hc_slots.streams_f32 != unsafe { nil } && row_bytes > 0 && eff_toks.len > 0 {
		if m.mtp_head.prev_trunk_streams[slot] == unsafe { nil } {
			if buf := cuda.malloc_device(row_bytes) {
				m.mtp_head.prev_trunk_streams[slot] = buf
			}
		}
		if m.mtp_head.prev_trunk_streams[slot] != unsafe { nil } {
			last_src := unsafe { voidptr(u64(m.hc_slots.streams_f32) + u64(eff_toks.len - 1) * row_bytes) }
			cuda.memcpy_async(m.mtp_head.prev_trunk_streams[slot], last_src, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		}
	}
	m.set_mtp_kv_len(slot, start_pos + token_ids.len)
	m.set_mtp_last_draft_steps(slot, 0)
}

pub fn (mut m Qwen4ExpModel) resync_mtp_kv(slot int, accepted int, accepted_toks []u32, base_pos int, block_table []i32, dry_run bool) ! {
	if slot < 0 || !m.mtp_head.active {
		return
	}
	if base_pos == 0 {
		m.reset_mtp_kv(slot)
	}
	cur_kv := m.mtp_kv_len(slot)
	last_steps := m.mtp_last_draft_steps(slot)
	mut adv := if accepted >= 0 { 1 + accepted } else { 1 }
	if !dry_run && cuda.is_cuda_enabled() && m.hc_slots.streams_f32 != unsafe { nil } {
		m.mirror_mtp_sealkv_if_pending()!
		if last_steps == 0 && accepted_toks.len > 0 {
			mut resync_pos := []i32{len: accepted_toks.len}
			for i := 0; i < accepted_toks.len; i++ {
				resync_pos[i] = i32(base_pos + i)
			}
			prev_ptr := if cur_kv > 0 && slot < m.mtp_head.prev_trunk_streams.len {
				m.mtp_head.prev_trunk_streams[slot]
			} else {
				unsafe { nil }
			}
			m.run_mtp_kv_populate(slot, accepted_toks, resync_pos, block_table, cur_kv, m.hc_slots.streams_f32, true, prev_ptr, dry_run)!
			adv = accepted_toks.len
		} else if accepted >= 1 {
			mut resync_toks := []u32{cap: accepted}
			if accepted_toks.len >= accepted + 1 {
				for i := 0; i < accepted; i++ {
					resync_toks << accepted_toks[1 + i]
				}
			} else {
				for i := 0; i < accepted && i < accepted_toks.len; i++ {
					resync_toks << accepted_toks[i]
				}
			}
			if resync_toks.len > 0 {
				mut resync_pos := []i32{len: resync_toks.len}
				for i := 0; i < resync_toks.len; i++ {
					resync_pos[i] = i32(base_pos + 1 + i)
				}
				m.run_mtp_kv_populate(slot, resync_toks, resync_pos, block_table, cur_kv + 1, m.hc_slots.streams_f32, false, unsafe { nil }, dry_run)!
			}
		}
		if accepted_toks.len > 0 {
			hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
			hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
			row_bytes := u64(hc_mult) * u64(hidden_dim) * 4
			for m.mtp_head.prev_trunk_streams.len <= slot {
				m.mtp_head.prev_trunk_streams << voidptr(unsafe { nil })
			}
			if m.mtp_head.prev_trunk_streams[slot] == unsafe { nil } && row_bytes > 0 {
				if buf := cuda.malloc_device(row_bytes) {
					m.mtp_head.prev_trunk_streams[slot] = buf
				}
			}
			if m.mtp_head.prev_trunk_streams[slot] != unsafe { nil } && row_bytes > 0 {
				last_src := unsafe { voidptr(u64(m.hc_slots.streams_f32) + u64(accepted_toks.len - 1) * row_bytes) }
				cuda.memcpy_async(m.mtp_head.prev_trunk_streams[slot], last_src, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			}
		}
	} else if last_steps == 0 && accepted_toks.len > adv {
		adv = accepted_toks.len
	}
	m.set_mtp_kv_len(slot, cur_kv + adv)
	m.set_mtp_last_draft_steps(slot, 0)
}

// build_compact_verify_tree builds a 2-branch speculative tree (<= 8 nodes):
// node 0 = root_tok (parent -1), nodes 1..d = main chain (parent 0..d-1),
// optional node d+1 = alt_depth1_tok (parent 0) when d >= 2 and alt differs from draft_toks[0].
pub fn build_compact_verify_tree(root_tok u32, draft_toks []u32, alt_depth1_tok u32, base_pos int) ([]u32, []i32, []i32, []u16) {
	max_main := if draft_toks.len > 6 { 6 } else { draft_toks.len }
	has_alt := max_main >= 2 && alt_depth1_tok != draft_toks[0] && (1 + max_main + 1) <= 8
	n_nodes := 1 + max_main + if has_alt { 1 } else { 0 }
	mut toks := []u32{cap: n_nodes}
	mut pos := []i32{cap: n_nodes}
	mut parents := []i32{cap: n_nodes}
	toks << root_tok
	pos << i32(base_pos)
	parents << i32(-1)
	for i := 0; i < max_main; i++ {
		toks << draft_toks[i]
		pos << i32(base_pos + 1 + i)
		parents << i32(i)
	}
	if has_alt {
		toks << alt_depth1_tok
		pos << i32(base_pos + 1)
		parents << i32(0)
	}
	mut masks := []u16{len: n_nodes}
	for r := 0; r < n_nodes; r++ {
		mut bits := u16(1 << r)
		mut p := int(parents[r])
		for hops := 0; hops < n_nodes && p >= 0 && p < n_nodes; hops++ {
			bits |= u16(1 << p)
			p = int(parents[p])
		}
		masks[r] = bits
	}
	return toks, pos, parents, masks
}

// verify_tree_greedy walks the compact verify tree from root (node 0) matching
// each node's target greedy prediction against its children, returning the
// accepted node indices (including root 0), accepted draft tokens, and bonus token.
pub fn verify_tree_greedy(tree_toks []u32, parent_idx []i32, target_next []i32) ([]i32, []u32, u32) {
	if tree_toks.len == 0 || target_next.len == 0 {
		return []i32{}, []u32{}, u32(0)
	}
	mut path := [i32(0)]
	mut accepted := []u32{}
	mut cur := 0
	mut bonus := if target_next[0] >= 0 { u32(target_next[0]) } else { u32(0) }
	for hops := 0; hops < tree_toks.len && cur < target_next.len; hops++ {
		pred := target_next[cur]
		if pred < 0 {
			break
		}
		bonus = u32(pred)
		mut matched_child := -1
		for c := 1; c < tree_toks.len && c < parent_idx.len; c++ {
			if int(parent_idx[c]) == cur && i32(tree_toks[c]) == pred {
				matched_child = c
				break
			}
		}
		if matched_child < 0 {
			break
		}
		path << i32(matched_child)
		accepted << tree_toks[matched_child]
		cur = matched_child
	}
	return path, accepted, bonus
}

// verify_mtp_tree_step runs a single TreeWY speculative verification pass when
// cfg.spec_tree_enabled is true and commits the winning branch via commit_tree_verify_state_slot.
pub fn (mut m Qwen4ExpModel) verify_mtp_tree_step(slot int, root_tok u32, draft_toks []u32, alt_depth1_tok u32, base_pos int, block_table []i32, dry_run bool) !([]u32, u32, []i32) {
	if !m.cfg.spec_tree_enabled || draft_toks.len < 2 {
		return []u32{}, u32(0), []i32{}
	}
	toks, pos, parents, masks := build_compact_verify_tree(root_tok, draft_toks, alt_depth1_tok, base_pos)
	m.snapshot_ple_slot(slot)
	res := m.forward_step(ForwardBatch{
		token_ids:       toks
		positions:       pos
		seq_lens:        [i32(base_pos)]
		block_table:     block_table
		slot_ids:        [i32(slot)]
		extra_tokens:    toks.len
		sample_last_n:   toks.len
		is_prefill:      false
		staged_gdn:      m.cfg.gdn_staged
		temperature:     0.0
		top_k:           1
		top_p:           1.0
		rep_penalty:     1.0
		dry_run:         dry_run
		use_cuda_graph:  false, dflash_active: m.dflash_ready()
		tree_parent_idx: parents
		tree_mask:       masks
	})!
	path, accepted, bonus := verify_tree_greedy(toks, parents, res.next_tokens)
	m.commit_tree_verify_state_slot(slot, base_pos, path)!
	return accepted, bonus, path
}
