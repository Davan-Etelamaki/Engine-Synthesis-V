module diffusion

import cuda
import math

// GpuUnetStepGraph owns a request-local CUDA Graph capturing a steady SD1.5/SDXL
// UNet denoising step with complete cache-key binding (dims, in_ch, out_ch,
// ctx_len, has_cn, pag_perturb_mid, tome_ratio, freeu, use_kv_cache, weights
// pointer/epoch, lora_epoch, scope arena backing, and d_nonfinite pointer).
// Strictly per-request: always release via free(stream) before exit.
struct GpuUnetStepGraph {
mut:
	graph           cuda.Graph
	exec            cuda.GraphExec
	captured        bool
	stream          cuda.Stream
	weights_ptr     voidptr
	weights_epoch   u64
	lora_epoch      u64
	scope_active    voidptr
	scope_capacity  u64
	d_nonfinite_ptr voidptr
	cross_kv_ptr    voidptr
	use_kv_cache    bool
	kv_ctx_hash     u64
	kv_lora_epoch   u64
	arch            DiffusionArch
	width           int
	height          int
	in_ch           int
	out_ch          int
	ctx_len         int
	has_cn          bool
	pag_perturb_mid bool
	tome_ratio_bits u32
	freeu_b1_bits   u32
	freeu_b2_bits   u32
	freeu_s1_bits   u32
	freeu_s2_bits   u32
	use_micro_cond  bool
	lat_bytes       u64
	ctx_bytes       u64
	out_bytes       u64
	t_in_dim        int
	d_zero_lat      voidptr
	d_scaled_lat    voidptr
	d_ctx_in        voidptr
	d_t_val         voidptr
	d_sinu          voidptr
	d_t_silu        voidptr
	d_out_eps       voidptr
	replays         u64
}

// free_on_stream synchronizes stream (falling back to g.stream when nil), destroys
// the captured CUDA Graph/GraphExec pair, and frees all owned device buffers.
// Idempotent across repeated calls.
fn (mut g GpuUnetStepGraph) free_on_stream(stream cuda.Stream) {
	sync_s := if stream != unsafe { nil } { stream } else { g.stream }
	if sync_s != unsafe { nil } {
		sync_stream_log(sync_s, 'GpuUnetStepGraph.free')
	}
	cuda.graph_destroy_pair(g.graph, g.exec)
	g.graph = unsafe { nil }
	g.exec = unsafe { nil }
	g.stream = unsafe { nil }
	if g.d_zero_lat != unsafe { nil } {
		cuda.free_device(g.d_zero_lat)
		g.d_zero_lat = unsafe { nil }
	}
	if g.d_scaled_lat != unsafe { nil } {
		cuda.free_device(g.d_scaled_lat)
		g.d_scaled_lat = unsafe { nil }
	}
	if g.d_ctx_in != unsafe { nil } {
		cuda.free_device(g.d_ctx_in)
		g.d_ctx_in = unsafe { nil }
	}
	if g.d_t_val != unsafe { nil } {
		cuda.free_device(g.d_t_val)
		g.d_t_val = unsafe { nil }
	}
	if g.d_sinu != unsafe { nil } {
		cuda.free_device(g.d_sinu)
		g.d_sinu = unsafe { nil }
	}
	if g.d_t_silu != unsafe { nil } {
		cuda.free_device(g.d_t_silu)
		g.d_t_silu = unsafe { nil }
	}
	if g.d_out_eps != unsafe { nil } {
		cuda.free_device(g.d_out_eps)
		g.d_out_eps = unsafe { nil }
	}
	g.captured = false
	g.weights_ptr = unsafe { nil }
	g.weights_epoch = 0
	g.lora_epoch = 0
	g.scope_active = unsafe { nil }
	g.scope_capacity = 0
	g.d_nonfinite_ptr = unsafe { nil }
	g.cross_kv_ptr = unsafe { nil }
	g.use_kv_cache = false
	g.kv_ctx_hash = 0
	g.kv_lora_epoch = 0
	g.arch = .sd15
	g.width = 0
	g.height = 0
	g.in_ch = 0
	g.out_ch = 0
	g.ctx_len = 0
	g.has_cn = false
	g.pag_perturb_mid = false
	g.tome_ratio_bits = 0
	g.freeu_b1_bits = 0
	g.freeu_b2_bits = 0
	g.freeu_s1_bits = 0
	g.freeu_s2_bits = 0
	g.use_micro_cond = false
	g.lat_bytes = 0
	g.ctx_bytes = 0
	g.out_bytes = 0
	g.t_in_dim = 0
	g.replays = 0
}

// free releases all graph and device buffer resources using g.stream (idempotent).
fn (mut g GpuUnetStepGraph) free() {
	g.free_on_stream(g.stream)
}

// GpuSdUnetCfgBatchedParams collects device-resident inputs for a batched bsz=2
// CFG forward pass (cond + uncond) sharing the canonical UNet helper contracts.
struct GpuSdUnetCfgBatchedParams {
	d_latent         voidptr
	width            int
	height           int
	sigma            f32
	d_pos_ctx        voidptr
	pos_ctx_len      int
	d_pos_pool       voidptr
	d_neg_ctx        voidptr
	neg_ctx_len      int
	d_neg_pool       voidptr
	micro_cond       SdxlMicroCond
	d_out_pos        voidptr
	d_out_neg        voidptr
	step_frac        f32
	loras_by_key     map[string][]GpuLoraAdapter
	control_units    []ControlNetUnit
	control_hints    []voidptr
	hint_h           int
	hint_w           int
	controlnets      []GpuClassicControlNet
	cross_kv_pos     &GpuUnetCrossKvCache = unsafe { nil }
	cross_kv_neg     &GpuUnetCrossKvCache = unsafe { nil }
	d_nonfinite      &int                 = unsafe { nil }
	pag_perturb_mid  bool
	spectral_balance SpectralBalanceConfig
	tome_ratio       f32
}

struct UnetPromTensorEntry {
	dev_ptr    voidptr
	bytes      u64
	bf16_bytes u64
}

struct UnetWeightsPromSnap {
	active       bool
	has_non_bf16 bool
	pre_epoch    u64
	pre_exl3_ep  u64
	dense_len    int
	exl3_len     int
	pre_ws_bytes u64
	pre_exl3_b   u64
	pre_vram     u64
	pre_bf16_cnt int
	non_bf16     map[string]UnetPromTensorEntry
	fixed        map[string]UnetPromTensorEntry
	pre_bf16_map map[string]UnetPromTensorEntry
}

fn unet_exl3_epoch(w &GpuModelWeights) u64 {
	mut h := u64(14695981039346656037) ^ u64(w.exl3_layers.len)
	h *= u64(1099511628211)
	mut ekeys := w.exl3_layers.keys()
	ekeys.sort()
	for k in ekeys {
		l := w.exl3_layers[k] or { continue }
		for v in [u64(l.trellis), u64(l.suh), u64(l.svh), l.total_bytes] {
			h = (h ^ v) * u64(1099511628211)
		}
	}
	return h
}

fn unet_non_bf16_target_bytes(buf &GpuTensorBuf) (bool, u64) {
	dt := buf.dtype.trim_space().to_upper()
	elem_bytes := match dt {
		'F8_E4M3', 'FP8', 'FP8_E4M3' { u64(1) }
		'F16', 'FP16', 'FLOAT16' { u64(2) }
		'F32', 'FP32', 'FLOAT32' { u64(4) }
		else { return false, u64(0) }
	}
	return buf.bytes % elem_bytes == 0, (buf.bytes / elem_bytes) * u64(2)
}

fn unet_bf16_cache_stats(w &GpuModelWeights) (int, u64) {
	mut non_exl3 := 0
	mut exl3_b := u64(0)
	for k, b in w.bf16_cache {
		if k.starts_with('__exl3_had_bf16__:') {
			exl3_b += b.bytes
		} else {
			non_exl3++
		}
	}
	return non_exl3, exl3_b
}

fn unet_capture_prom_snap(w &GpuModelWeights, pre_epoch u64) UnetWeightsPromSnap {
	pre_bf16_cnt, _ := unet_bf16_cache_stats(w)
	mut non_bf16 := map[string]UnetPromTensorEntry{}
	for k, buf in w.dense_tensors {
		can_prom, bf16_bytes := unet_non_bf16_target_bytes(&buf)
		if can_prom {
			non_bf16[k] = UnetPromTensorEntry{
				dev_ptr:    buf.dev_ptr
				bytes:      buf.bytes
				bf16_bytes: bf16_bytes
			}
		}
	}
	if non_bf16.len == 0 {
		return UnetWeightsPromSnap{
			active:       true
			pre_epoch:    pre_epoch
			dense_len:    w.dense_tensors.len
			exl3_len:     w.exl3_layers.len
			pre_ws_bytes: w.workspace_bytes
			pre_exl3_b:   w.exl3_had_cache_bytes
			pre_vram:     w.total_vram_bytes
			pre_bf16_cnt: pre_bf16_cnt
		}
	}
	mut fixed := map[string]UnetPromTensorEntry{}
	for k, buf in w.dense_tensors {
		if k !in non_bf16 {
			fixed[k] = UnetPromTensorEntry{
				dev_ptr: buf.dev_ptr
				bytes:   buf.bytes
			}
		}
	}
	mut pre_bf16_map := map[string]UnetPromTensorEntry{}
	for k, buf in w.bf16_cache {
		pre_bf16_map[k] = UnetPromTensorEntry{
			dev_ptr: buf.dev_ptr
			bytes:   buf.bytes
		}
	}
	return UnetWeightsPromSnap{
		active:       true
		has_non_bf16: true
		pre_epoch:    pre_epoch
		pre_exl3_ep:  unet_exl3_epoch(w)
		dense_len:    w.dense_tensors.len
		exl3_len:     w.exl3_layers.len
		pre_ws_bytes: w.workspace_bytes
		pre_exl3_b:   w.exl3_had_cache_bytes
		pre_vram:     w.total_vram_bytes
		pre_bf16_cnt: pre_bf16_cnt
		non_bf16:     non_bf16
		fixed:        fixed
		pre_bf16_map: pre_bf16_map
	}
}

// unet_verify_promoted_epoch returns (true, post_epoch) strictly when every
// change to w since snap was a legitimate lazy non-BF16 -> BF16 promotion or
// workspace/EXL3-cache growth; key changes, exl3 edits, or BF16 swaps return false.
fn unet_verify_promoted_epoch(w &GpuModelWeights, snap &UnetWeightsPromSnap) (bool, u64) {
	if !snap.active {
		return false, u64(0)
	}
	if !snap.has_non_bf16 {
		pre_excl := snap.pre_ws_bytes + snap.pre_exl3_b
		pre_w := if snap.pre_vram >= pre_excl { snap.pre_vram - pre_excl } else { u64(0) }
		non_exl3_cnt, exl3_b := unet_bf16_cache_stats(w)
		expected_vram := pre_w + w.workspace_bytes + w.exl3_had_cache_bytes
		cur_epoch := unet_weights_epoch(w)
		same := w.dense_tensors.len == snap.dense_len && w.exl3_layers.len == snap.exl3_len
			&& non_exl3_cnt == snap.pre_bf16_cnt && w.workspace_bytes >= snap.pre_ws_bytes
			&& w.exl3_had_cache_bytes >= snap.pre_exl3_b && exl3_b == w.exl3_had_cache_bytes
			&& w.total_vram_bytes == expected_vram && cur_epoch == snap.pre_epoch
		return same, cur_epoch
	}
	if w.dense_tensors.len != snap.dense_len || w.exl3_layers.len != snap.exl3_len
		|| w.workspace_bytes < snap.pre_ws_bytes || w.exl3_had_cache_bytes < snap.pre_exl3_b
		|| unet_exl3_epoch(w) != snap.pre_exl3_ep {
		return false, snap.pre_epoch
	}
	mut expected_vram := snap.pre_vram
	for k, post_buf in w.dense_tensors {
		if entry := snap.non_bf16[k] {
			if post_buf.dev_ptr == entry.dev_ptr && post_buf.bytes == entry.bytes {
				continue
			}
			if !is_bf16_dtype(post_buf.dtype) || post_buf.bytes != entry.bf16_bytes {
				return false, snap.pre_epoch
			}
			if expected_vram >= entry.bytes {
				expected_vram -= entry.bytes
			}
			expected_vram += entry.bf16_bytes
		} else if fixed := snap.fixed[k] {
			if post_buf.dev_ptr != fixed.dev_ptr || post_buf.bytes != fixed.bytes {
				return false, snap.pre_epoch
			}
		} else {
			return false, snap.pre_epoch
		}
	}
	mut seen_prev := 0
	mut exl3_b := u64(0)
	for k, cur in w.bf16_cache {
		if k.starts_with('__exl3_had_bf16__:') {
			exl3_b += cur.bytes
			if prev := snap.pre_bf16_map[k] {
				seen_prev++
				if cur.dev_ptr != prev.dev_ptr || cur.bytes != prev.bytes {
					return false, snap.pre_epoch
				}
			}
			continue
		}
		if prev := snap.pre_bf16_map[k] {
			seen_prev++
			if cur.dev_ptr == prev.dev_ptr && cur.bytes == prev.bytes {
				continue
			}
			if expected_vram >= prev.bytes {
				expected_vram -= prev.bytes
			}
		}
		entry := snap.non_bf16[k] or { return false, snap.pre_epoch }
		if !is_bf16_dtype(cur.dtype) || cur.bytes != entry.bf16_bytes {
			return false, snap.pre_epoch
		}
		expected_vram += cur.bytes
	}
	if seen_prev != snap.pre_bf16_map.len || exl3_b != w.exl3_had_cache_bytes {
		return false, snap.pre_epoch
	}
	if w.workspace_bytes > snap.pre_ws_bytes {
		expected_vram += w.workspace_bytes - snap.pre_ws_bytes
	}
	if w.exl3_had_cache_bytes > snap.pre_exl3_b {
		expected_vram += w.exl3_had_cache_bytes - snap.pre_exl3_b
	}
	if w.total_vram_bytes != expected_vram {
		return false, snap.pre_epoch
	}
	return true, unet_weights_epoch(w)
}

fn unet_sync_promoted_cross_kv(w &GpuModelWeights, snap &UnetWeightsPromSnap, ck_a &GpuUnetCrossKvCache, ck_b &GpuUnetCrossKvCache) {
	if !snap.active || (ck_a == unsafe { nil } && ck_b == unsafe { nil }) {
		return
	}
	if !snap.has_non_bf16 && w.workspace_bytes == snap.pre_ws_bytes
		&& w.total_vram_bytes == snap.pre_vram && w.bf16_cache.len == snap.pre_bf16_cnt {
		return
	}
	ok, post_we := unet_verify_promoted_epoch(w, snap)
	if !ok || post_we == snap.pre_epoch {
		return
	}
	w_ptr := voidptr(w)
	for ck_in in [ck_a, ck_b] {
		if ck_in == unsafe { nil } {
			continue
		}
		mut ck := unsafe { &GpuUnetCrossKvCache(ck_in) }
		if ck.ctx_ptr != unsafe { nil } && ck.weights_ptr == w_ptr
			&& ck.weights_epoch == snap.pre_epoch {
			ck.weights_epoch = post_we
		}
	}
}

fn unet_weights_epoch(w &GpuModelWeights) u64 {
	excl := w.workspace_bytes + w.exl3_had_cache_bytes
	weights_vram := if w.total_vram_bytes >= excl { w.total_vram_bytes - excl } else { u64(0) }
	mut h := u64(14695981039346656037)
	for v in [u64(w.dense_tensors.len), u64(w.exl3_layers.len), weights_vram] {
		h = (h ^ v) * u64(1099511628211)
	}
	mut dkeys := w.dense_tensors.keys()
	dkeys.sort()
	for k in dkeys {
		buf := w.dense_tensors[k] or { continue }
		for v in [u64(buf.dev_ptr), buf.bytes] {
			h = (h ^ v) * u64(1099511628211)
		}
	}
	mut ekeys := w.exl3_layers.keys()
	ekeys.sort()
	for k in ekeys {
		l := w.exl3_layers[k] or { continue }
		for v in [u64(l.trellis), u64(l.suh), u64(l.svh), l.total_bytes] {
			h = (h ^ v) * u64(1099511628211)
		}
	}
	return h
}

fn unet_resolve_t_in_dim(cfg &SdUnetConfig, w &GpuModelWeights) int {
	if l := w.exl3_layers['time_mlp1'] { return l.in_features }
	if b := w.dense_tensors['time_mlp1.weight'] { return int(b.shape[1]) }
	if b := w.dense_tensors['time_mlp1'] { return int(b.shape[1]) }
	return cfg.block_channels[0]
}

fn unet_effective_spectral_balance(cfg &SdUnetConfig, override SpectralBalanceConfig) SpectralBalanceConfig {
	return if !spectral_balance_is_unity(override) { override } else { cfg.spectral_balance }
}

fn unet_has_active_controlnet(params &GpuSdUnetForwardParams) bool {
	for unit in params.control_units {
		if unit.enabled && unit.weight != 0.0 && params.step_frac >= unit.guidance_start
			&& params.step_frac <= unit.guidance_end {
			return true
		}
	}
	return false
}

fn unet_bf16_slice(base voidptr, elem_offset u64) voidptr {
	return unsafe { voidptr(u64(base) + elem_offset * 2) }
}

fn unet_bf16_to_f32_host(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn unet_f32_to_bf16_host(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

// gpu_unet_apply_tome_self_attn runs UNet BasicTransformerBlock self-attention
// on GPU with real bipartite cosine token merging matching token_merge.v
// semantics (build_bipartite_merge_map + GPU Q/K/V + SDPA + to_out + GPU
// diff_embed_lookup_bf16 unmerge gather). Returns a scope-owned [hw, ch] BF16 buffer.
fn gpu_unet_apply_tome_self_attn(cfg &SdUnetConfig, mut w GpuModelWeights, mut scope GpuBufScope, bp string, d_n1 voidptr, hw int, ch int, num_heads int, head_dim int, sm_scale f32, loras_by_key map[string][]GpuLoraAdapter, pag_id bool, tome_ratio f32, stream cuda.Stream) !voidptr {
	_ = cfg
	if d_n1 == unsafe { nil } {
		return error('gpu_unet_apply_tome_self_attn: d_n1 must be non-nil')
	}
	if hw <= 0 || ch <= 0 || num_heads <= 0 || head_dim <= 0 {
		return error('gpu_unet_apply_tome_self_attn: invalid dims hw=${hw} ch=${ch} heads=${num_heads} hd=${head_dim}')
	}
	if !is_finite_f32(tome_ratio) || tome_ratio < f32(0.0) || tome_ratio > f32(0.7) {
		return error('gpu_unet_apply_tome_self_attn: tome_ratio must be finite in [0.0, 0.7], got ${tome_ratio}')
	}
	full_elems := checked_mul_u64(u64(hw), u64(ch))!
	full_bytes := checked_mul_u64(full_elems, 2)!
	target_remove := int(math.floor(f64(hw) * f64(tome_ratio) + 1e-6))
	if tome_ratio == f32(0.0) || hw < 2 || target_remove <= 0 {
		d_q1 := scope.alloc(full_bytes)!
		d_k1 := scope.alloc(full_bytes)!
		d_v1 := scope.alloc(full_bytes)!
		d_a1 := scope.alloc(full_bytes)!
		d_o1 := scope.alloc(full_bytes)!
		d2_linear_bf16(mut w, mut scope, '${bp}.attn1.to_q', d_n1, d_q1, hw, ch, ch,
			unet_loras_for(loras_by_key, '${bp}.attn1.to_q'), stream)!
		d2_linear_bf16(mut w, mut scope, '${bp}.attn1.to_k', d_n1, d_k1, hw, ch, ch,
			unet_loras_for(loras_by_key, '${bp}.attn1.to_k'), stream)!
		d2_linear_bf16(mut w, mut scope, '${bp}.attn1.to_v', d_n1, d_v1, hw, ch, ch,
			unet_loras_for(loras_by_key, '${bp}.attn1.to_v'), stream)!
		if pag_id {
			d2_check_rc(cuda.memcpy_async(d_a1, d_v1, full_bytes,
				cuda.cuda_memcpy_device_to_device, stream), '${bp}.attn1.tome_pag_id')!
		} else {
			d2_check_rc(cuda.diff_gqa_sdpa_bf16(d_q1, d_k1, d_v1, d_a1, hw, hw, num_heads,
				num_heads, head_dim, 0, sm_scale, stream), '${bp}.attn1.tome_id_sdpa')!
		}
		d2_linear_bf16(mut w, mut scope, '${bp}.attn1.to_out', d_a1, d_o1, hw, ch, ch,
			unet_loras_for(loras_by_key, '${bp}.attn1.to_out'), stream)!
		return d_o1
	}

	// Build exact bipartite cosine merge map matching token_merge.v.
	if stream != unsafe { nil } {
		d2_check_rc(cuda.stream_synchronize(stream), '${bp}.tome.sync_d2h')!
	}
	mut h_bf16 := []u16{len: int(full_elems)}
	d2_check_rc(cuda.memcpy_sync(voidptr(h_bf16.data), d_n1, full_bytes,
		cuda.cuda_memcpy_device_to_host), '${bp}.tome.d2h')!
	mut h_f32 := []f32{len: int(full_elems)}
	for i, b in h_bf16 {
		h_f32[i] = unet_bf16_to_f32_host(b)
	}
	mp, n1_merged := build_bipartite_merge_map(h_f32, hw, ch, tome_ratio)!
	m_len := mp.merged_len
	if m_len <= 0 || m_len > hw {
		return error('gpu_unet_apply_tome_self_attn: invalid merged_len=${m_len} for hw=${hw}')
	}

	// Build flat unmerge gather index table orig_idx -> merged_row in [0, m_len).
	mut orig_to_row := []int{len: hw, init: -1}
	mut unmerge_idx := []i32{len: hw, init: i32(-1)}
	for row, orig_idx in mp.keep_indices {
		if orig_idx < 0 || orig_idx >= hw || orig_to_row[orig_idx] >= 0 {
			return error('gpu_unet_apply_tome_self_attn: invalid keep index ${orig_idx}')
		}
		orig_to_row[orig_idx] = row
		unmerge_idx[orig_idx] = i32(row)
	}
	for k := 0; k < mp.merge_src.len; k++ {
		src := mp.merge_src[k]
		dst := mp.merge_dst[k]
		if src < 0 || src >= hw || dst < 0 || dst >= hw || orig_to_row[dst] < 0 {
			return error('gpu_unet_apply_tome_self_attn: invalid merge pair (${src}, ${dst})')
		}
		unmerge_idx[src] = i32(orig_to_row[dst])
	}
	for i, idx in unmerge_idx {
		if idx < 0 || int(idx) >= m_len {
			return error('gpu_unet_apply_tome_self_attn: unmapped original token ${i}')
		}
	}

	// Upload merged BF16 tokens and unmerge gather indices into scope buffers.
	m_elems := checked_mul_u64(u64(m_len), u64(ch))!
	m_bytes := checked_mul_u64(m_elems, 2)!
	mut h_m_bf16 := []u16{len: int(m_elems)}
	for i, v in n1_merged {
		h_m_bf16[i] = unet_f32_to_bf16_host(v)
	}
	d_n1_m := scope.alloc(m_bytes)!
	d_idx := scope.alloc(checked_mul_u64(u64(hw), u64(sizeof(i32)))!)!
	mut h2d_pending := false
	defer {
		if h2d_pending && stream != unsafe { nil } {
			sync_stream_log(stream, '${bp}.tome.h2d_cleanup')
		}
	}
	d2_check_rc(cuda.memcpy_async(d_n1_m, voidptr(h_m_bf16.data), m_bytes,
		cuda.cuda_memcpy_host_to_device, stream), '${bp}.tome.h2d_tok')!
	h2d_pending = true
	d2_check_rc(cuda.memcpy_async(d_idx, voidptr(unmerge_idx.data), u64(hw) * u64(sizeof(i32)),
		cuda.cuda_memcpy_host_to_device, stream), '${bp}.tome.h2d_idx')!
	// Sync immediately so host slices h_m_bf16/unmerge_idx are safe to release on any error path.
	d2_check_rc(cuda.stream_synchronize(stream), '${bp}.tome.sync_h2d_done')!
	h2d_pending = false

	// Run Q/K/V, self-attention SDPA, and to_out strictly at reduced length m_len on GPU.
	d_q1 := scope.alloc(m_bytes)!
	d_k1 := scope.alloc(m_bytes)!
	d_v1 := scope.alloc(m_bytes)!
	d_a1 := scope.alloc(m_bytes)!
	d_o1_m := scope.alloc(m_bytes)!
	d2_linear_bf16(mut w, mut scope, '${bp}.attn1.to_q', d_n1_m, d_q1, m_len, ch, ch,
		unet_loras_for(loras_by_key, '${bp}.attn1.to_q'), stream)!
	d2_linear_bf16(mut w, mut scope, '${bp}.attn1.to_k', d_n1_m, d_k1, m_len, ch, ch,
		unet_loras_for(loras_by_key, '${bp}.attn1.to_k'), stream)!
	d2_linear_bf16(mut w, mut scope, '${bp}.attn1.to_v', d_n1_m, d_v1, m_len, ch, ch,
		unet_loras_for(loras_by_key, '${bp}.attn1.to_v'), stream)!
	if pag_id {
		d2_check_rc(cuda.memcpy_async(d_a1, d_v1, m_bytes, cuda.cuda_memcpy_device_to_device,
			stream), '${bp}.attn1.tome_pag_id')!
	} else {
		d2_check_rc(cuda.diff_gqa_sdpa_bf16(d_q1, d_k1, d_v1, d_a1, m_len, m_len, num_heads,
			num_heads, head_dim, 0, sm_scale, stream), '${bp}.attn1.tome_sdpa')!
	}
	d2_linear_bf16(mut w, mut scope, '${bp}.attn1.to_out', d_a1, d_o1_m, m_len, ch, ch,
		unet_loras_for(loras_by_key, '${bp}.attn1.to_out'), stream)!

	// Unmerge back to full [hw, ch] sequence length on GPU via bounded gather kernel.
	d_o1 := scope.alloc(full_bytes)!
	d2_check_rc(cuda.diff_embed_lookup_bf16(unsafe { &int(d_idx) }, d_o1_m, d_o1, hw, ch,
		m_len, stream), '${bp}.attn1.tome_unmerge')!
	return d_o1
}

// unet_write_t_silu_gpu updates d_t_val, d_sinu (via device-pointer sinusoidal
// kernel safe for replay), and d_t_silu outside CUDA Graph capture so dynamic
// sigma, d_pooled, and micro_cond changes remain exact on every replay.
fn unet_write_t_silu_gpu(cfg &SdUnetConfig, mut w GpuModelWeights, mut scope GpuBufScope, sigma f32, d_pooled voidptr, micro SdxlMicroCond, t_in_dim int, d_t_val voidptr, d_sinu voidptr, d_t_silu voidptr, stream cuda.Stream) ! {
	t_val := sd_unet_sigma_to_timestep(sigma)
	d2_check_rc(cuda.diff_broadcast_f32(unsafe { &f32(d_t_val) }, t_val, 1, stream),
		'unet_graph.t_val_write')!
	d2_check_rc(cuda.diff_sinusoidal_embed_ex_bf16(unsafe { &f32(d_t_val) }, d_sinu, 1,
		i32(t_in_dim), f32(10000.0), 1, 0, stream), 'unet_graph.time_sinu')!
	d_t_h := scope.alloc(u64(cfg.time_embed_dim) * 2)!
	d2_linear_bf16(mut w, mut scope, 'time_mlp1', d_sinu, d_t_h, 1, t_in_dim, cfg.time_embed_dim,
		[]GpuLoraAdapter{}, stream)!
	d2_check_rc(cuda.diff_act_bf16(d_t_h, d_t_h, i64(cfg.time_embed_dim), 0, stream),
		'unet_graph.time_mlp1.silu')!
	d_t_emb := scope.alloc(u64(cfg.time_embed_dim) * 2)!
	d2_linear_bf16(mut w, mut scope, 'time_mlp2', d_t_h, d_t_emb, 1, cfg.time_embed_dim,
		cfg.time_embed_dim, []GpuLoraAdapter{}, stream)!
	if cfg.use_micro_cond {
		if d_pooled == unsafe { nil } {
			return error('gpu_unet_graph_step: SDXL micro_cond requires non-nil d_pooled')
		}
		d_add := scope.alloc(u64(cfg.projection_dim) * 2)!
		d2_check_rc(cuda.memcpy_async(d_add, d_pooled, u64(cfg.pooled_dim) * 2,
			cuda.cuda_memcpy_device_to_device, stream), 'unet_graph.add_pooled')!
		fields := [micro.orig_h, micro.orig_w, micro.crop_y, micro.crop_x, micro.target_h,
			micro.target_w]
		for fi, fv in fields {
			if !is_finite_f32(fv) {
				return error('gpu_unet_graph_step: non-finite micro_cond field')
			}
			dst := d2_slice_bf16(d_add, cfg.pooled_dim + fi * cfg.add_time_proj_dim)
			d2_check_rc(cuda.diff_sinusoidal_embed_bf16(fv, dst, cfg.add_time_proj_dim,
				10000.0, 1.0, 1, stream), 'unet_graph.micro_sinu.${fi}')!
		}
		d_ah := scope.alloc(u64(cfg.time_embed_dim) * 2)!
		d2_linear_bf16(mut w, mut scope, 'add_linear1', d_add, d_ah, 1, cfg.projection_dim,
			cfg.time_embed_dim, []GpuLoraAdapter{}, stream)!
		d2_check_rc(cuda.diff_act_bf16(d_ah, d_ah, i64(cfg.time_embed_dim), 0, stream),
			'unet_graph.add_linear1.silu')!
		d_a_emb := scope.alloc(u64(cfg.time_embed_dim) * 2)!
		d2_linear_bf16(mut w, mut scope, 'add_linear2', d_ah, d_a_emb, 1, cfg.time_embed_dim,
			cfg.time_embed_dim, []GpuLoraAdapter{}, stream)!
		d2_check_rc(cuda.diff_add_bias_bf16(d_t_emb, d_a_emb, d_t_emb, 1, cfg.time_embed_dim,
			0, 1.0, stream), 'unet_graph.add_time_sum')!
	}
	d2_check_rc(cuda.diff_act_bf16(d_t_emb, d_t_silu, i64(cfg.time_embed_dim), 0, stream),
		'unet_graph.t_emb.silu')!
}

// gpu_unet_graph_step captures (on first call or cache-key mismatch) and replays
// an SD1.5/SDXL UNet denoising step inside a request-local CUDA Graph.
// Updates pre-scaled latent, context (when !use_kv_cache), and d_t_silu outside
// capture so every replay executes against exact runtime step inputs.
// Calls the canonical unet_sd_forward_core helper (zero duplicated layer math).
fn gpu_unet_graph_step(mut g GpuUnetStepGraph, cfg &SdUnetConfig, mut w GpuModelWeights, mut scope GpuBufScope, params &GpuSdUnetForwardParams, stream cuda.Stream) ! {
	cfg.validate()!
	if params.d_latent == unsafe { nil } || params.d_context == unsafe { nil }
		|| params.d_out_eps == unsafe { nil } {
		return error('gpu_unet_graph_step: latent, context, and out_eps pointers must be non-nil')
	}
	if params.width <= 0 || params.height <= 0 || params.ctx_len <= 0 {
		return error('gpu_unet_graph_step: width, height, and ctx_len must be positive')
	}
	if !is_finite_f32(params.sigma) || params.sigma < 0.0 || !is_finite_f32(params.step_frac) {
		return error('gpu_unet_graph_step: invalid sigma or step_frac')
	}
	if !is_finite_f32(params.tome_ratio) || params.tome_ratio < f32(0.0)
		|| params.tome_ratio > f32(0.7) {
		return error('gpu_unet_graph_step: invalid tome_ratio=${params.tome_ratio}')
	}
	if params.tome_ratio > f32(0.0) {
		return error('gpu_unet_graph_step: token_merge_ratio > 0 requires dynamic merge maps and cannot be captured in CUDA Graph')
	}
	has_cn := unet_has_active_controlnet(params)
	if has_cn {
		return error('gpu_unet_graph_step: active ControlNet residuals are rejected inside CUDA Graph capture')
	}
	if params.control_units.len != params.control_hints.len {
		return error('gpu_unet_graph_step: control_units (${params.control_units.len}) != control_hints (${params.control_hints.len})')
	}

	eff_sb := unet_effective_spectral_balance(cfg, params.spectral_balance)
	use_kv_cache := params.cross_kv != unsafe { nil }
	req_lora_epoch := unet_lora_epoch(params.loras_by_key)
	w_ptr := voidptr(&w)
	mut w_epoch := unet_weights_epoch(&w)
	nf_ptr := voidptr(params.d_nonfinite)
	kv_ptr := voidptr(params.cross_kv)
	tome_bits := math.f32_bits(params.tome_ratio)
	b1_bits := math.f32_bits(eff_sb.b1)
	b2_bits := math.f32_bits(eff_sb.b2)
	s1_bits := math.f32_bits(eff_sb.s1)
	s2_bits := math.f32_bits(eff_sb.s2)

	lat_elems_u64 := checked_mul_u64(checked_mul_u64(u64(cfg.in_channels),
		u64(params.height))!, u64(params.width))!
	lat_elems := int(lat_elems_u64)
	lat_bytes := checked_mul_u64(lat_elems_u64, 2)!
	ctx_bytes := checked_mul_u64(checked_mul_u64(u64(params.ctx_len), u64(cfg.context_dim))!,
		2)!
	out_bytes := checked_mul_u64(checked_mul_u64(checked_mul_u64(u64(cfg.out_channels),
		u64(params.height))!, u64(params.width))!, 2)!
	t_in_dim := unet_resolve_t_in_dim(cfg, &w)
	sinu_bytes := checked_mul_u64(u64(t_in_dim), 2)!
	t_silu_bytes := checked_mul_u64(u64(cfg.time_embed_dim), 2)!

	mut req_kv_hash := u64(0)
	mut req_kv_lora := u64(0)
	if use_kv_cache {
		ck := params.cross_kv
		if ck.ctx_hash != 0 && (ck.ctx_ptr != params.d_context || ck.ctx_len != params.ctx_len
			|| ck.lora_epoch != req_lora_epoch || ck.weights_ptr != w_ptr
			|| ck.weights_epoch != w_epoch) {
			return error('gpu_unet_graph_step: cross_kv binding mismatch (cached we=${ck.weights_epoch} len=${ck.ctx_len} epoch=${ck.lora_epoch} vs req we=${w_epoch} len=${params.ctx_len} epoch=${req_lora_epoch})')
		}
		req_kv_hash = ck.ctx_hash
		req_kv_lora = ck.lora_epoch
	}

	c_in := f32(1.0 / math.sqrt(f64(params.sigma) * f64(params.sigma) + 1.0))

	mut key_match := g.captured && g.stream == stream && g.weights_ptr == w_ptr && g.weights_epoch == w_epoch
		&& g.lora_epoch == req_lora_epoch && g.scope_active == scope.active
		&& g.scope_capacity == scope.capacity && g.d_nonfinite_ptr == nf_ptr
		&& g.cross_kv_ptr == kv_ptr && g.use_kv_cache == use_kv_cache
		&& g.kv_ctx_hash == req_kv_hash && g.kv_lora_epoch == req_kv_lora
		&& g.arch == cfg.arch && g.width == params.width && g.height == params.height
		&& g.in_ch == cfg.in_channels && g.out_ch == cfg.out_channels
		&& g.ctx_len == params.ctx_len && g.has_cn == has_cn
		&& g.pag_perturb_mid == params.pag_perturb_mid && g.tome_ratio_bits == tome_bits
		&& g.freeu_b1_bits == b1_bits && g.freeu_b2_bits == b2_bits
		&& g.freeu_s1_bits == s1_bits && g.freeu_s2_bits == s2_bits
		&& g.use_micro_cond == cfg.use_micro_cond && g.lat_bytes == lat_bytes
		&& g.ctx_bytes == ctx_bytes && g.out_bytes == out_bytes && g.t_in_dim == t_in_dim
	if use_kv_cache && req_kv_hash == 0 {
		key_match = false
	}

	if !key_match {
		g.free_on_stream(stream)
		g.stream = stream
		g.d_zero_lat = cuda.malloc_device(lat_bytes) or {
			g.free_on_stream(stream)
			return err
		}
		g.d_scaled_lat = cuda.malloc_device(lat_bytes) or {
			g.free_on_stream(stream)
			return err
		}
		if !use_kv_cache {
			g.d_ctx_in = cuda.malloc_device(ctx_bytes) or {
				g.free_on_stream(stream)
				return err
			}
		}
		g.d_t_val = cuda.malloc_device(u64(sizeof(f32))) or {
			g.free_on_stream(stream)
			return err
		}
		g.d_sinu = cuda.malloc_device(sinu_bytes) or {
			g.free_on_stream(stream)
			return err
		}
		g.d_t_silu = cuda.malloc_device(t_silu_bytes) or {
			g.free_on_stream(stream)
			return err
		}
		g.d_out_eps = cuda.malloc_device(out_bytes) or {
			g.free_on_stream(stream)
			return err
		}
		d2_check_rc(cuda.memset_async(g.d_zero_lat, 0, lat_bytes, stream),
			'unet_graph.zero_lat_init') or {
			g.free_on_stream(stream)
			return err
		}

		// Pre-warm scope arena and cross_kv via one eager pass before capture so
		// stream capture performs zero cudaMalloc and zero KV map mutations.
		scope.reset()
		cap_params := GpuSdUnetForwardParams{
			...params
			d_context: if use_kv_cache { params.d_context } else { g.d_ctx_in }
			d_out_eps: g.d_out_eps
		}
		if !use_kv_cache {
			d2_check_rc(cuda.memcpy_async(g.d_ctx_in, params.d_context, ctx_bytes,
				cuda.cuda_memcpy_device_to_device, stream), 'unet_graph.warm_ctx_copy') or {
				g.free_on_stream(stream)
				return err
			}
		}
		warm_prom_snap := unet_capture_prom_snap(&w, w_epoch)
		unet_sd_forward_core(cfg, mut w, mut scope, &cap_params, unsafe { nil }, unsafe { nil },
			false, true, stream) or {
			g.free_on_stream(stream)
			return err
		}
		prom_ok, post_w_epoch := unet_verify_promoted_epoch(&w, &warm_prom_snap)
		if !prom_ok {
			g.free_on_stream(stream)
			return error('gpu_unet_graph_step: unexpected weight mutation during warm pass')
		}
		w_epoch = post_w_epoch
		if use_kv_cache {
			ck := params.cross_kv
			req_kv_hash = ck.ctx_hash
			req_kv_lora = ck.lora_epoch
		}

		// Populate fixed runtime inputs outside capture, then reset scope for capture.
		d2_check_rc(cuda.diff_add_bias_bf16(g.d_zero_lat, params.d_latent, g.d_scaled_lat, 1,
			lat_elems, 0, c_in, stream), 'unet_graph.init_scale_lat') or {
			g.free_on_stream(stream)
			return err
		}
		scope.reset()
		unet_write_t_silu_gpu(cfg, mut w, mut scope, params.sigma, params.d_pooled,
			params.micro_cond, t_in_dim, g.d_t_val, g.d_sinu, g.d_t_silu, stream) or {
			g.free_on_stream(stream)
			return err
		}
		d2_check_rc(cuda.stream_synchronize(stream), 'unet_graph.pre_capture_sync') or {
			g.free_on_stream(stream)
			return err
		}

		scope.reset()
		rc_begin := cuda.stream_begin_capture(stream)
		if rc_begin != 0 {
			g.free_on_stream(stream)
			return error('gpu_unet_graph_step: stream_begin_capture failed rc=${rc_begin}')
		}
		unet_sd_forward_core(cfg, mut w, mut scope, &cap_params, g.d_scaled_lat, g.d_t_silu,
			true, false, stream) or {
			mut tmp_gr := cuda.Graph(unsafe { nil })
			mut tmp_ex := cuda.GraphExec(unsafe { nil })
			rc_abort := cuda.stream_end_capture_and_instantiate(stream, &tmp_gr, &tmp_ex)
			cuda.graph_destroy_pair(tmp_gr, tmp_ex)
			g.free_on_stream(stream)
			return error('gpu_unet_graph_step: capture body failed (${err}; abort_rc=${rc_abort})')
		}
		mut gr := cuda.Graph(unsafe { nil })
		mut ex := cuda.GraphExec(unsafe { nil })
		rc_end := cuda.stream_end_capture_and_instantiate(stream, &gr, &ex)
		if rc_end != 0 {
			g.free_on_stream(stream)
			return error('gpu_unet_graph_step: stream_end_capture_and_instantiate failed rc=${rc_end}')
		}
		g.graph = gr
		g.exec = ex
		g.captured = true
		g.weights_ptr = w_ptr
		g.weights_epoch = w_epoch
		g.lora_epoch = req_lora_epoch
		g.scope_active = scope.active
		g.scope_capacity = scope.capacity
		g.d_nonfinite_ptr = nf_ptr
		g.cross_kv_ptr = kv_ptr
		g.use_kv_cache = use_kv_cache
		g.kv_ctx_hash = req_kv_hash
		g.kv_lora_epoch = req_kv_lora
		g.arch = cfg.arch
		g.width = params.width
		g.height = params.height
		g.in_ch = cfg.in_channels
		g.out_ch = cfg.out_channels
		g.ctx_len = params.ctx_len
		g.has_cn = has_cn
		g.pag_perturb_mid = params.pag_perturb_mid
		g.tome_ratio_bits = tome_bits
		g.freeu_b1_bits = b1_bits
		g.freeu_b2_bits = b2_bits
		g.freeu_s1_bits = s1_bits
		g.freeu_s2_bits = s2_bits
		g.use_micro_cond = cfg.use_micro_cond
		g.lat_bytes = lat_bytes
		g.ctx_bytes = ctx_bytes
		g.out_bytes = out_bytes
		g.t_in_dim = t_in_dim
	} else {
		// Replay path: update fixed input buffers outside the graph.
		if !use_kv_cache {
			d2_check_rc(cuda.memcpy_async(g.d_ctx_in, params.d_context, ctx_bytes,
				cuda.cuda_memcpy_device_to_device, stream), 'unet_graph.replay_ctx_copy')!
		}
		d2_check_rc(cuda.diff_add_bias_bf16(g.d_zero_lat, params.d_latent, g.d_scaled_lat, 1,
			lat_elems, 0, c_in, stream), 'unet_graph.replay_scale_lat')!
		scope.reset()
		unet_write_t_silu_gpu(cfg, mut w, mut scope, params.sigma, params.d_pooled,
			params.micro_cond, t_in_dim, g.d_t_val, g.d_sinu, g.d_t_silu, stream)!
	}

	rc_launch := cuda.graph_launch(g.exec, stream)
	if rc_launch != 0 {
		return error('gpu_unet_graph_step: graph_launch failed rc=${rc_launch}')
	}
	g.replays++
	d2_check_rc(cuda.memcpy_async(params.d_out_eps, g.d_out_eps, out_bytes,
		cuda.cuda_memcpy_device_to_device, stream), 'unet_graph.out_copy')!
}

fn unet_batched_groupnorm_gpu(mut w GpuModelWeights, mut scope GpuBufScope, prefix string, d_x voidptr, ch int, hw int, num_groups int, eps f32, with_silu bool, stream cuda.Stream) !voidptr {
	d_g := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.gamma', '${prefix}.weight'],
		i64(ch), stream)!
	d_b := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.beta', '${prefix}.bias'], i64(ch),
		stream)!
	d_out := scope.alloc(checked_mul_u64(checked_mul_u64(u64(2 * ch), u64(hw))!, 2)!)!
	groupnorm_silu_bf16(d_x, d_g, d_b, d_out, 2, ch, hw, num_groups, eps, with_silu, stream)!
	return d_out
}

fn unet_batched_conv2d_bf16(mut w GpuModelWeights, mut scope GpuBufScope, key string, d_x voidptr, h_in int, w_in int, stride_h int, stride_w int, pad_h int, pad_w int, d_extra_bias voidptr, stream cuda.Stream) !(voidptr, int, int, int) {
	w_key := if '${key}.weight' in w.dense_tensors { '${key}.weight' } else { key }
	b_key := '${key}.bias'
	buf := w.dense_tensors[w_key] or {
		return error('gpu_unet_fast: missing conv weight ${w_key}')
	}
	if buf.shape.len != 4 && buf.shape.len != 2 {
		return error('gpu_unet_fast: conv weight ${w_key} must have rank 4 or 2, got ${buf.shape.len}')
	}
	out_ch := int(buf.shape[0])
	in_ch := int(buf.shape[1])
	kh := if buf.shape.len == 4 { int(buf.shape[2]) } else { 1 }
	kw := if buf.shape.len == 4 { int(buf.shape[3]) } else { 1 }
	h_out, w_out := unet_conv2d_dims(h_in, w_in, kh, kw, stride_h, stride_w, pad_h, pad_w)!
	d_w := d2_require_bf16_ptr(mut w, mut scope, w_key, i64(out_ch) * i64(in_ch) * i64(kh) * i64(kw),
		stream)!
	mut d_b := d2_optional_bf16_ptr(mut w, mut scope, b_key, i64(out_ch), stream)!
	if d_extra_bias != unsafe { nil } {
		d_comb := scope.alloc(u64(out_ch) * 2)!
		if d_b != unsafe { nil } {
			d2_check_rc(cuda.diff_add_bias_bf16(d_b, d_extra_bias, d_comb, 1, out_ch, 0, 1.0,
				stream), 'unet_b2.conv.bias_add(${key})')!
		} else {
			d2_check_rc(cuda.memcpy_async(d_comb, d_extra_bias, u64(out_ch) * 2,
				cuda.cuda_memcpy_device_to_device, stream), 'unet_b2.conv.bias_copy(${key})')!
		}
		d_b = d_comb
	}
	d_out := scope.alloc(checked_mul_u64(checked_mul_u64(u64(2 * out_ch), u64(h_out))!,
		checked_mul_u64(u64(w_out), 2)!)!)!
	conv2d_bf16(d_x, d_w, d_b, d_out, 2, in_ch, h_in, w_in, out_ch, kh, kw, stride_h,
		stride_w, pad_h, pad_w, stream)!
	return d_out, out_ch, h_out, w_out
}

fn unet_batched_resnet_gpu(cfg &SdUnetConfig, mut w GpuModelWeights, mut scope GpuBufScope, prefix string, d_x voidptr, in_ch int, out_ch int, h_in int, w_in int, d_t_silu_pos voidptr, d_t_silu_neg voidptr, shared_time bool, stream cuda.Stream) !voidptr {
	hw := h_in * w_in
	d_n1 := unet_batched_groupnorm_gpu(mut w, mut scope, '${prefix}.norm1', d_x, in_ch, hw,
		cfg.num_groups, cfg.norm_eps, true, stream)!

	d_h1 := if shared_time {
		d_t_proj := scope.alloc(u64(out_ch) * 2)!
		d2_linear_bf16(mut w, mut scope, '${prefix}.time_proj', d_t_silu_pos, d_t_proj, 1,
			cfg.time_embed_dim, out_ch, []GpuLoraAdapter{}, stream)!
		h1, _, _, _ := unet_batched_conv2d_bf16(mut w, mut scope, '${prefix}.conv1', d_n1,
			h_in, w_in, 1, 1, 1, 1, d_t_proj, stream)!
		h1
	} else {
		// SDXL pooled CLIP-G embeddings differ between cond/uncond, so run conv1 per slice
		// with each slice's fused bias + time_proj to preserve exact scalar parity.
		d_tp_pos := scope.alloc(u64(out_ch) * 2)!
		d_tp_neg := scope.alloc(u64(out_ch) * 2)!
		d2_linear_bf16(mut w, mut scope, '${prefix}.time_proj', d_t_silu_pos, d_tp_pos, 1,
			cfg.time_embed_dim, out_ch, []GpuLoraAdapter{}, stream)!
		d2_linear_bf16(mut w, mut scope, '${prefix}.time_proj', d_t_silu_neg, d_tp_neg, 1,
			cfg.time_embed_dim, out_ch, []GpuLoraAdapter{}, stream)!
		in_one := u64(in_ch) * u64(hw)
		out_one := u64(out_ch) * u64(hw)
		d_h1_cat := scope.alloc(checked_mul_u64(2 * out_one, 2)!)!
		d_h1_p, _, _, _ := unet_conv2d_bf16(mut w, mut scope, '${prefix}.conv1', d_n1, h_in,
			w_in, 1, 1, 1, 1, d_tp_pos, stream)!
		d_h1_n, _, _, _ := unet_conv2d_bf16(mut w, mut scope, '${prefix}.conv1',
			unet_bf16_slice(d_n1, in_one), h_in, w_in, 1, 1, 1, 1, d_tp_neg, stream)!
		d2_check_rc(cuda.memcpy_async(d_h1_cat, d_h1_p, out_one * 2,
			cuda.cuda_memcpy_device_to_device, stream), 'unet_b2.resnet.h1_p')!
		d2_check_rc(cuda.memcpy_async(unet_bf16_slice(d_h1_cat, out_one), d_h1_n, out_one * 2,
			cuda.cuda_memcpy_device_to_device, stream), 'unet_b2.resnet.h1_n')!
		d_h1_cat
	}

	d_n2 := unet_batched_groupnorm_gpu(mut w, mut scope, '${prefix}.norm2', d_h1, out_ch, hw,
		cfg.num_groups, cfg.norm_eps, true, stream)!
	d_h2, _, _, _ := unet_batched_conv2d_bf16(mut w, mut scope, '${prefix}.conv2', d_n2, h_in,
		w_in, 1, 1, 1, 1, unsafe { nil }, stream)!
	d_sc := if in_ch != out_ch || '${prefix}.conv_shortcut.weight' in w.dense_tensors {
		sc, _, _, _ := unet_batched_conv2d_bf16(mut w, mut scope, '${prefix}.conv_shortcut', d_x,
			h_in, w_in, 1, 1, 0, 0, unsafe { nil }, stream)!
		sc
	} else {
		d_x
	}
	d_out := scope.alloc(checked_mul_u64(checked_mul_u64(u64(2 * out_ch), u64(hw))!, 2)!)!
	d2_check_rc(cuda.diff_add_bias_bf16(d_h2, d_sc, d_out, 2 * out_ch, hw, 0, 1.0, stream),
		'unet_b2.resnet.add(${prefix})')!
	return d_out
}

fn unet_batched_spatial_transformer_gpu(cfg &SdUnetConfig, mut w GpuModelWeights, mut scope GpuBufScope, prefix string, d_x voidptr, ch int, h_in int, w_in int, d_pos_ctx voidptr, pos_ctx_len int, d_neg_ctx voidptr, neg_ctx_len int, depth int, loras_by_key map[string][]GpuLoraAdapter, kv_pos &GpuUnetCrossKvCache, kv_neg &GpuUnetCrossKvCache, pag_perturb bool, tome_ratio f32, stream cuda.Stream) !voidptr {
	hw := h_in * w_in
	b2_rows := 2 * hw
	one_elems := u64(hw) * u64(ch)
	b2_bytes := checked_mul_u64(2 * one_elems, 2)!
	num_heads, head_dim := cfg.resolve_attn_heads_and_dim(ch)!
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))

	d_norm := unet_batched_groupnorm_gpu(mut w, mut scope, '${prefix}.norm', d_x, ch, hw,
		cfg.num_groups, cfg.norm_eps, false, stream)!
	d_pin, _, _, _ := unet_batched_conv2d_bf16(mut w, mut scope, '${prefix}.proj_in', d_norm,
		h_in, w_in, 1, 1, 0, 0, unsafe { nil }, stream)!

	d_seq := scope.alloc(b2_bytes)!
	d2_transpose_bf16_d2d(d_pin, d_seq, ch, hw, stream)!
	d2_transpose_bf16_d2d(unet_bf16_slice(d_pin, one_elems), unet_bf16_slice(d_seq, one_elems),
		ch, hw, stream)!

	for bi in 0 .. depth {
		blk_mark := scope.save_mark()
		bp := '${prefix}.transformer_blocks.${bi}'
		// Self-attention (batched Q/K/V/O & LayerNorm across 2*hw rows; per-slice SDPA).
		d_n1 := unet_layernorm_gpu(mut w, mut scope, '${bp}.norm1', d_seq, b2_rows, ch,
			cfg.norm_eps, stream)!
		mut d_o1 := voidptr(unsafe { nil })
		if tome_ratio > 0.0 && hw >= 2 {
			d_o1_cat := scope.alloc(b2_bytes)!
			d_o1_p := gpu_unet_apply_tome_self_attn(cfg, mut w, mut scope, bp, d_n1, hw, ch,
				num_heads, head_dim, sm_scale, loras_by_key, pag_perturb && bi == depth / 2,
				tome_ratio, stream)!
			d_o1_n := gpu_unet_apply_tome_self_attn(cfg, mut w, mut scope, bp,
				unet_bf16_slice(d_n1, one_elems), hw, ch, num_heads, head_dim, sm_scale,
				loras_by_key, pag_perturb && bi == depth / 2, tome_ratio, stream)!
			d2_check_rc(cuda.memcpy_async(d_o1_cat, d_o1_p, one_elems * 2,
				cuda.cuda_memcpy_device_to_device, stream), '${bp}.b2.attn1.tome_p')!
			d2_check_rc(cuda.memcpy_async(unet_bf16_slice(d_o1_cat, one_elems), d_o1_n,
				one_elems * 2, cuda.cuda_memcpy_device_to_device, stream),
				'${bp}.b2.attn1.tome_n')!
			d_o1 = d_o1_cat
		} else {
			d_q1 := scope.alloc(b2_bytes)!
			d_k1 := scope.alloc(b2_bytes)!
			d_v1 := scope.alloc(b2_bytes)!
			d_a1 := scope.alloc(b2_bytes)!
			d_o1_full := scope.alloc(b2_bytes)!
			d2_linear_bf16(mut w, mut scope, '${bp}.attn1.to_q', d_n1, d_q1, b2_rows, ch, ch,
				unet_loras_for(loras_by_key, '${bp}.attn1.to_q'), stream)!
			d2_linear_bf16(mut w, mut scope, '${bp}.attn1.to_k', d_n1, d_k1, b2_rows, ch, ch,
				unet_loras_for(loras_by_key, '${bp}.attn1.to_k'), stream)!
			d2_linear_bf16(mut w, mut scope, '${bp}.attn1.to_v', d_n1, d_v1, b2_rows, ch, ch,
				unet_loras_for(loras_by_key, '${bp}.attn1.to_v'), stream)!
			if pag_perturb && bi == depth / 2 {
				d2_check_rc(cuda.memcpy_async(d_a1, d_v1, b2_bytes,
					cuda.cuda_memcpy_device_to_device, stream), '${bp}.b2.attn1.pag_id')!
			} else {
				for b in 0 .. 2 {
					off := u64(b) * one_elems
					d2_check_rc(cuda.diff_gqa_sdpa_bf16(unet_bf16_slice(d_q1, off),
						unet_bf16_slice(d_k1, off), unet_bf16_slice(d_v1, off),
						unet_bf16_slice(d_a1, off), hw, hw, num_heads, num_heads, head_dim, 0,
						sm_scale, stream), '${bp}.b2.attn1.sdpa.${b}')!
				}
			}
			d2_linear_bf16(mut w, mut scope, '${bp}.attn1.to_out', d_a1, d_o1_full, b2_rows, ch,
				ch, unet_loras_for(loras_by_key, '${bp}.attn1.to_out'), stream)!
			d_o1 = d_o1_full
		}
		d2_check_rc(cuda.diff_add_bias_bf16(d_seq, d_o1, d_seq, b2_rows, ch, 0, 1.0, stream),
			'${bp}.b2.attn1.res')!

		// Cross-attention (batched norm/to_q/to_out; canonical per-branch GpuUnetCrossKvCache).
		d_n2 := unet_layernorm_gpu(mut w, mut scope, '${bp}.norm2', d_seq, b2_rows, ch,
			cfg.norm_eps, stream)!
		d_q2 := scope.alloc(b2_bytes)!
		d_a2 := scope.alloc(b2_bytes)!
		d_o2 := scope.alloc(b2_bytes)!
		d2_linear_bf16(mut w, mut scope, '${bp}.attn2.to_q', d_n2, d_q2, b2_rows, ch, ch,
			unet_loras_for(loras_by_key, '${bp}.attn2.to_q'), stream)!
		d_k2_p, d_v2_p := unet_cross_kv_get_or_project_ns(cfg, mut w, mut scope, kv_pos, '', bp,
			d_pos_ctx, pos_ctx_len, ch, loras_by_key, stream)!
		d_k2_n, d_v2_n := unet_cross_kv_get_or_project_ns(cfg, mut w, mut scope, kv_neg, '', bp,
			d_neg_ctx, neg_ctx_len, ch, loras_by_key, stream)!
		d2_check_rc(cuda.diff_gqa_sdpa_bf16(d_q2, d_k2_p, d_v2_p, d_a2, hw, pos_ctx_len,
			num_heads, num_heads, head_dim, 0, sm_scale, stream), '${bp}.b2.attn2.sdpa.0')!
		d2_check_rc(cuda.diff_gqa_sdpa_bf16(unet_bf16_slice(d_q2, one_elems), d_k2_n, d_v2_n,
			unet_bf16_slice(d_a2, one_elems), hw, neg_ctx_len, num_heads, num_heads, head_dim,
			0, sm_scale, stream), '${bp}.b2.attn2.sdpa.1')!
		d2_linear_bf16(mut w, mut scope, '${bp}.attn2.to_out', d_a2, d_o2, b2_rows, ch, ch,
			unet_loras_for(loras_by_key, '${bp}.attn2.to_out'), stream)!
		d2_check_rc(cuda.diff_add_bias_bf16(d_seq, d_o2, d_seq, b2_rows, ch, 0, 1.0, stream),
			'${bp}.b2.attn2.res')!

		// Batched GEGLU feed-forward across 2*hw rows.
		d_n3 := unet_layernorm_gpu(mut w, mut scope, '${bp}.norm3', d_seq, b2_rows, ch,
			cfg.norm_eps, stream)!
		ff1_key := '${bp}.ff.net.0'
		ff1_out_dim := if l := w.exl3_layers[ff1_key] {
			l.out_features
		} else if b := w.dense_tensors['${ff1_key}.weight'] {
			int(b.shape[0])
		} else if b := w.dense_tensors[ff1_key] {
			int(b.shape[0])
		} else {
			ch * 8
		}
		if ff1_out_dim <= 0 || ff1_out_dim % 2 != 0 {
			return error('gpu_unet_fast: invalid ff1_out_dim=${ff1_out_dim} at ${ff1_key}')
		}
		ff_dim := ff1_out_dim / 2
		d_vg := scope.alloc(checked_mul_u64(checked_mul_u64(u64(b2_rows), u64(ff1_out_dim))!,
			2)!)!
		d2_linear_bf16(mut w, mut scope, ff1_key, d_n3, d_vg, b2_rows, ch, ff1_out_dim,
			unet_loras_for(loras_by_key, ff1_key), stream)!
		d_act := scope.alloc(checked_mul_u64(checked_mul_u64(u64(b2_rows), u64(ff_dim))!, 2)!)!
		d2_check_rc(cuda.diff_swiglu_strided_bf16(d_vg, i32(ff1_out_dim), i32(ff_dim), 0, d_act,
			i32(b2_rows), i32(ff_dim), 1, stream), '${bp}.b2.geglu.act')!
		d_fo := scope.alloc(b2_bytes)!
		d2_linear_bf16(mut w, mut scope, '${bp}.ff.net.2', d_act, d_fo, b2_rows, ff_dim, ch,
			unet_loras_for(loras_by_key, '${bp}.ff.net.2'), stream)!
		d2_check_rc(cuda.diff_add_bias_bf16(d_seq, d_fo, d_seq, b2_rows, ch, 0, 1.0, stream),
			'${bp}.b2.ff.res')!
		scope.restore_mark(blk_mark)
	}

	d_nchw := scope.alloc(b2_bytes)!
	d2_transpose_bf16_d2d(d_seq, d_nchw, hw, ch, stream)!
	d2_transpose_bf16_d2d(unet_bf16_slice(d_seq, one_elems), unet_bf16_slice(d_nchw, one_elems),
		hw, ch, stream)!
	d_pout, _, _, _ := unet_batched_conv2d_bf16(mut w, mut scope, '${prefix}.proj_out', d_nchw,
		h_in, w_in, 1, 1, 0, 0, unsafe { nil }, stream)!
	d_out := scope.alloc(b2_bytes)!
	d2_check_rc(cuda.diff_add_bias_bf16(d_x, d_pout, d_out, 2 * ch, hw, 0, 1.0, stream),
		'${prefix}.b2.proj_out.res')!
	return d_out
}

fn unet_bind_cross_kv(ck_in &GpuUnetCrossKvCache, w_ptr voidptr, w_epoch u64, d_ctx voidptr, ctx_len int, context_dim int, stream cuda.Stream) !&GpuUnetCrossKvCache {
	if ck_in == unsafe { nil } {
		return unsafe { &GpuUnetCrossKvCache(nil) }
	}
	mut ck := unsafe { &GpuUnetCrossKvCache(ck_in) }
	ctx_bytes := checked_mul_u64(checked_mul_u64(u64(ctx_len), u64(context_dim))!, 2)!
	req_hash := unet_ctx_sample_hash(d_ctx, ctx_bytes, stream)!
	if ck.ctx_hash != 0 && ck.ctx_hash != req_hash {
		return error('gpu_unet_forward_cfg_batched: cross_kv context content hash mismatch (cached=${ck.ctx_hash} vs req=${req_hash})')
	}
	if ck.ctx_ptr != unsafe { nil } && (ck.weights_ptr != w_ptr || ck.weights_epoch != w_epoch) {
		return error('gpu_unet_forward_cfg_batched: cross_kv weights mismatch (cached we=${ck.weights_epoch} vs req we=${w_epoch})')
	}
	if ck.ctx_ptr == unsafe { nil } {
		ck.ctx_hash = req_hash
	}
	ck.fwd_ctx_hash = req_hash
	ck.fwd_weights_ptr = w_ptr
	ck.fwd_weights_epoch = w_epoch
	return ck
}

// gpu_unet_forward_cfg_batched executes cond + uncond CFG in a single batched
// bsz=2 pass across convs, norms, projections, GEGLU FF, and residuals while
// reusing per-branch GpuUnetCrossKvCache and canonical gpu_unet_sd.v helpers.
fn gpu_unet_forward_cfg_batched(cfg &SdUnetConfig, mut w GpuModelWeights, mut scope GpuBufScope, params &GpuSdUnetCfgBatchedParams, stream cuda.Stream) ! {
	cfg.validate()!
	if params.d_latent == unsafe { nil } || params.d_pos_ctx == unsafe { nil }
		|| params.d_neg_ctx == unsafe { nil } || params.d_out_pos == unsafe { nil }
		|| params.d_out_neg == unsafe { nil } {
		return error('gpu_unet_forward_cfg_batched: required pointers must be non-nil')
	}
	if params.d_out_pos == params.d_out_neg {
		return error('gpu_unet_forward_cfg_batched: d_out_pos and d_out_neg must not alias')
	}
	if params.width <= 0 || params.height <= 0 || params.pos_ctx_len <= 0
		|| params.neg_ctx_len <= 0 {
		return error('gpu_unet_forward_cfg_batched: width, height, and ctx_len must be positive')
	}
	if !is_finite_f32(params.sigma) || params.sigma < 0.0 || !is_finite_f32(params.step_frac) {
		return error('gpu_unet_forward_cfg_batched: invalid sigma or step_frac')
	}
	if !is_finite_f32(params.tome_ratio) || params.tome_ratio < f32(0.0)
		|| params.tome_ratio > f32(0.7) {
		return error('gpu_unet_forward_cfg_batched: invalid tome_ratio=${params.tome_ratio}')
	}
	if params.control_units.len != params.control_hints.len {
		return error('gpu_unet_forward_cfg_batched: control_units (${params.control_units.len}) != control_hints (${params.control_hints.len})')
	}
	if params.cross_kv_pos != unsafe { nil }
		&& voidptr(params.cross_kv_pos) == voidptr(params.cross_kv_neg)
		&& (params.d_pos_ctx != params.d_neg_ctx || params.pos_ctx_len != params.neg_ctx_len) {
		return error('gpu_unet_forward_cfg_batched: cross_kv_pos and cross_kv_neg cannot alias for distinct contexts')
	}

	w_ptr := voidptr(&w)
	has_cross_kv := params.cross_kv_pos != unsafe { nil } || params.cross_kv_neg != unsafe { nil }
	w_epoch := if has_cross_kv {
		unet_weights_epoch(&w)
	} else {
		u64(0)
	}
	prom_snap := if has_cross_kv {
		unet_capture_prom_snap(&w, w_epoch)
	} else {
		UnetWeightsPromSnap{}
	}
	mut ck_pos := unet_bind_cross_kv(params.cross_kv_pos, w_ptr, w_epoch, params.d_pos_ctx,
		params.pos_ctx_len, cfg.context_dim, stream)!
	defer {
		if ck_pos != unsafe { nil } {
			ck_pos.fwd_ctx_hash = 0
			ck_pos.fwd_weights_ptr = unsafe { nil }
			ck_pos.fwd_weights_epoch = 0
			if ck_pos.ctx_ptr == unsafe { nil } {
				ck_pos.ctx_hash = 0
			}
		}
	}
	mut ck_neg := if params.cross_kv_neg != unsafe { nil }
		&& voidptr(params.cross_kv_neg) == voidptr(params.cross_kv_pos) {
		ck_pos
	} else {
		unet_bind_cross_kv(params.cross_kv_neg, w_ptr, w_epoch, params.d_neg_ctx,
			params.neg_ctx_len, cfg.context_dim, stream)!
	}
	defer {
		if ck_neg != unsafe { nil } && voidptr(ck_neg) != voidptr(ck_pos) {
			ck_neg.fwd_ctx_hash = 0
			ck_neg.fwd_weights_ptr = unsafe { nil }
			ck_neg.fwd_weights_epoch = 0
			if ck_neg.ctx_ptr == unsafe { nil } {
				ck_neg.ctx_hash = 0
			}
		}
	}

	// Precondition noisy latent once and replicate into [2, in_ch, H, W].
	c_in := f32(1.0 / math.sqrt(f64(params.sigma) * f64(params.sigma) + 1.0))
	lat_one_u64 := checked_mul_u64(checked_mul_u64(u64(cfg.in_channels), u64(params.height))!,
		u64(params.width))!
	lat_one_bytes := checked_mul_u64(lat_one_u64, 2)!
	d_zero := scope.alloc(lat_one_bytes)!
	d2_check_rc(cuda.memset_async(d_zero, 0, lat_one_bytes, stream), 'unet_b2.zero_lat')!
	d_scaled_b2 := scope.alloc(checked_mul_u64(lat_one_bytes, 2)!)!
	d2_check_rc(cuda.diff_add_bias_bf16(d_zero, params.d_latent, d_scaled_b2, 1, int(lat_one_u64),
		0, c_in, stream), 'unet_b2.scale_lat.0')!
	d2_check_rc(cuda.memcpy_async(unet_bf16_slice(d_scaled_b2, lat_one_u64), d_scaled_b2,
		lat_one_bytes, cuda.cuda_memcpy_device_to_device, stream), 'unet_b2.scale_lat.1')!

	// Time embedding (+ optional SDXL micro-cond pooled embeddings).
	d_t_emb_pos := unet_time_embedding_gpu(cfg, mut w, mut scope, params.sigma, params.d_pos_pool,
		params.micro_cond, stream)!
	d_t_silu_pos := scope.alloc(u64(cfg.time_embed_dim) * 2)!
	d2_check_rc(cuda.diff_act_bf16(d_t_emb_pos, d_t_silu_pos, i64(cfg.time_embed_dim), 0, stream),
		'unet_b2.t_emb.silu.pos')!
	shared_time := !cfg.use_micro_cond || params.d_pos_pool == params.d_neg_pool
	d_t_silu_neg := if shared_time {
		d_t_silu_pos
	} else {
		d_t_emb_neg := unet_time_embedding_gpu(cfg, mut w, mut scope, params.sigma,
			params.d_neg_pool, params.micro_cond, stream)!
		d_ts_neg := scope.alloc(u64(cfg.time_embed_dim) * 2)!
		d2_check_rc(cuda.diff_act_bf16(d_t_emb_neg, d_ts_neg, i64(cfg.time_embed_dim), 0,
			stream), 'unet_b2.t_emb.silu.neg')!
		d_ts_neg
	}

	// Optional Classic Multi-ControlNet forward passes per CFG branch.
	mut cn_pos := []GpuControlNetSdResult{len: params.control_units.len, init: GpuControlNetSdResult{
		mid_res: unsafe { nil }
	}}
	mut cn_neg := []GpuControlNetSdResult{len: params.control_units.len, init: GpuControlNetSdResult{
		mid_res: unsafe { nil }
	}}
	mut cn_active := []bool{len: params.control_units.len}
	for ui, unit in params.control_units {
		if !unit.enabled {
			continue
		}
		if !is_finite_f32(unit.weight) || unit.weight < 0.0 || unit.weight > 4.0 {
			return error('gpu_unet_forward_cfg_batched: invalid controlnet weight ${unit.weight}')
		}
		if unit.weight == 0.0 || params.step_frac < unit.guidance_start
			|| params.step_frac > unit.guidance_end {
			continue
		}
		mut found := false
		for cn in params.controlnets {
			if cn.name == unit.model {
				// Do not share UNet cross_kv caches with ControlNet (distinct weights/LoRAs).
				cn_pos[ui] = gpu_controlnet_sd_forward_kv(cfg, &cn, mut scope, d_scaled_b2,
					params.height, params.width, d_t_silu_pos, params.d_pos_ctx,
					params.pos_ctx_len, params.control_hints[ui], params.hint_h, params.hint_w,
					unsafe { &GpuUnetCrossKvCache(nil) }, stream)!
				cn_neg[ui] = gpu_controlnet_sd_forward_kv(cfg, &cn, mut scope,
					unet_bf16_slice(d_scaled_b2, lat_one_u64), params.height, params.width,
					d_t_silu_neg, params.d_neg_ctx, params.neg_ctx_len,
					params.control_hints[ui], params.hint_h, params.hint_w,
					unsafe { &GpuUnetCrossKvCache(nil) }, stream)!
				cn_active[ui] = true
				found = true
				break
			}
		}
		if !found {
			return error('gpu_unet_forward_cfg_batched: controlnet ${unit.model} requested without loaded weights')
		}
	}

	// Encoder: conv_in -> down_blocks (batched n=2).
	mut d_h, mut cur_ch, mut cur_h, mut cur_w := unet_batched_conv2d_bf16(mut w, mut scope,
		'conv_in', d_scaled_b2, params.height, params.width, 1, 1, 1, 1, unsafe { nil },
		stream)!
	mut down_res := [d_h]
	mut down_ch := [cur_ch]
	mut down_h := [cur_h]
	mut down_w := [cur_w]

	for li, out_ch in cfg.block_channels {
		depth := cfg.transformer_depths[li]
		for ji in 0 .. cfg.layers_per_block {
			rp := 'down_blocks.${li}.resnets.${ji}'
			d_h = unet_batched_resnet_gpu(cfg, mut w, mut scope, rp, d_h, cur_ch, out_ch,
				cur_h, cur_w, d_t_silu_pos, d_t_silu_neg, shared_time, stream)!
			cur_ch = out_ch
			if depth > 0 {
				ap := 'down_blocks.${li}.attentions.${ji}'
				d_h = unet_batched_spatial_transformer_gpu(cfg, mut w, mut scope, ap, d_h,
					cur_ch, cur_h, cur_w, params.d_pos_ctx, params.pos_ctx_len,
					params.d_neg_ctx, params.neg_ctx_len, depth, params.loras_by_key,
					params.cross_kv_pos, params.cross_kv_neg, false, params.tome_ratio,
					stream)!
			}
			down_res << d_h
			down_ch << cur_ch
			down_h << cur_h
			down_w << cur_w
		}
		if li < cfg.block_channels.len - 1 {
			d_ds, ds_c, ds_h, ds_w := unet_batched_conv2d_bf16(mut w, mut scope,
				'down_blocks.${li}.downsample', d_h, cur_h, cur_w, 2, 2, 1, 1, unsafe { nil },
				stream)!
			d_h = d_ds
			cur_ch = ds_c
			cur_h = ds_h
			cur_w = ds_w
			down_res << d_h
			down_ch << cur_ch
			down_h << cur_h
			down_w << cur_w
		}
	}

	// Bottleneck mid block (batched n=2).
	mid_ch := cfg.block_channels[cfg.block_channels.len - 1]
	mid_depth := cfg.resolved_mid_depth()
	d_h = unet_batched_resnet_gpu(cfg, mut w, mut scope, 'mid_block.resnet1', d_h, mid_ch,
		mid_ch, cur_h, cur_w, d_t_silu_pos, d_t_silu_neg, shared_time, stream)!
	if mid_depth > 0 {
		d_h = unet_batched_spatial_transformer_gpu(cfg, mut w, mut scope,
			'mid_block.attentions.0', d_h, mid_ch, cur_h, cur_w, params.d_pos_ctx,
			params.pos_ctx_len, params.d_neg_ctx, params.neg_ctx_len, mid_depth,
			params.loras_by_key, params.cross_kv_pos, params.cross_kv_neg,
			params.pag_perturb_mid, params.tome_ratio, stream)!
	}
	d_h = unet_batched_resnet_gpu(cfg, mut w, mut scope, 'mid_block.resnet2', d_h, mid_ch,
		mid_ch, cur_h, cur_w, d_t_silu_pos, d_t_silu_neg, shared_time, stream)!

	// Inject Classic Multi-ControlNet residuals onto cond (slice 0) and uncond (slice 1).
	if params.control_units.len > 0 {
		total_res := down_res.len + 1
		for k in 0 .. down_res.len {
			elems := down_ch[k] * down_h[k] * down_w[k]
			for ui, unit in params.control_units {
				if !cn_active[ui] || cn_pos[ui].down_res.len <= k {
					continue
				}
				eff := controlnet_effective_weight(&unit, params.step_frac, k, total_res)
				if eff == 0.0 {
					continue
				}
				d2_check_rc(cuda.diff_add_bias_bf16(down_res[k], cn_pos[ui].down_res[k],
					down_res[k], 1, elems, 0, eff, stream), 'unet_b2.cn.down.p.${k}')!
				d_neg_dst := unet_bf16_slice(down_res[k], u64(elems))
				d2_check_rc(cuda.diff_add_bias_bf16(d_neg_dst, cn_neg[ui].down_res[k],
					d_neg_dst, 1, elems, 0, eff, stream), 'unet_b2.cn.down.n.${k}')!
			}
		}
		mid_elems := cur_ch * cur_h * cur_w
		for ui, unit in params.control_units {
			if !cn_active[ui] || cn_pos[ui].mid_res == unsafe { nil } {
				continue
			}
			eff := controlnet_effective_weight(&unit, params.step_frac, total_res - 1, total_res)
			if eff == 0.0 {
				continue
			}
			d2_check_rc(cuda.diff_add_bias_bf16(d_h, cn_pos[ui].mid_res, d_h, 1, mid_elems, 0,
				eff, stream), 'unet_b2.cn.mid.p')!
			d_neg_mid := unet_bf16_slice(d_h, u64(mid_elems))
			d2_check_rc(cuda.diff_add_bias_bf16(d_neg_mid, cn_neg[ui].mid_res, d_neg_mid, 1,
				mid_elems, 0, eff, stream), 'unet_b2.cn.mid.n')!
		}
	}

	// Decoder: up_blocks with per-slice skip concatenation and optional FreeU.
	eff_sb := unet_effective_spectral_balance(cfg, params.spectral_balance)
	for ui in 0 .. cfg.block_channels.len {
		level := cfg.block_channels.len - 1 - ui
		out_ch := cfg.block_channels[level]
		depth := cfg.transformer_depths[level]
		n_res := cfg.layers_per_block + 1
		for ji in 0 .. n_res {
			if down_res.len == 0 {
				return error('gpu_unet_forward_cfg_batched: skip connection underflow at up.${ui}.${ji}')
			}
			d_skip := down_res.pop()
			sk_ch := down_ch.pop()
			sk_h := down_h.pop()
			sk_w := down_w.pop()
			if sk_h != cur_h || sk_w != cur_w {
				return error('gpu_unet_forward_cfg_batched: skip spatial mismatch ${sk_h}x${sk_w} vs ${cur_h}x${cur_w}')
			}
			hw_u64 := checked_mul_u64(u64(cur_h), u64(cur_w))!
			h_one := checked_mul_u64(u64(cur_ch), hw_u64)!
			sk_one := checked_mul_u64(u64(sk_ch), hw_u64)!
			cat_one := checked_add_u64(h_one, sk_one)!
			bytes_h := checked_mul_u64(h_one, 2)!
			bytes_sk := checked_mul_u64(sk_one, 2)!
			d_cat := scope.alloc(checked_mul_u64(checked_mul_u64(cat_one, 2)!, 2)!)!
			apply_sb := ui < 2 && ji == 0 && !spectral_balance_is_unity(eff_sb)
			for b in 0 .. 2 {
				b_h_in := unet_bf16_slice(d_h, u64(b) * h_one)
				b_s_in := unet_bf16_slice(d_skip, u64(b) * sk_one)
				b_h_out := unet_bf16_slice(d_cat, u64(b) * cat_one)
				b_s_out := unet_bf16_slice(d_cat, u64(b) * cat_one + h_one)
				if apply_sb {
					b_gain := if ui == 0 { eff_sb.b1 } else { eff_sb.b2 }
					s_gain := if ui == 0 { eff_sb.s1 } else { eff_sb.s2 }
					d2_check_rc(cuda.diff_spectral_balance_bf16(b_h_in, b_h_out, i32(cur_ch),
						b_s_in, b_s_out, i32(sk_ch), i32(cur_h), i32(cur_w), b_gain, s_gain,
						stream), 'unet_b2.sb.gpu(${ui}.${b})')!
				} else {
					d2_check_rc(cuda.memcpy_async(b_h_out, b_h_in, bytes_h,
						cuda.cuda_memcpy_device_to_device, stream), 'unet_b2.skip.h.${b}')!
					d2_check_rc(cuda.memcpy_async(b_s_out, b_s_in, bytes_sk,
						cuda.cuda_memcpy_device_to_device, stream), 'unet_b2.skip.s.${b}')!
				}
			}

			rp := 'up_blocks.${ui}.resnets.${ji}'
			d_h = unet_batched_resnet_gpu(cfg, mut w, mut scope, rp, d_cat, cur_ch + sk_ch,
				out_ch, cur_h, cur_w, d_t_silu_pos, d_t_silu_neg, shared_time, stream)!
			cur_ch = out_ch
			if depth > 0 {
				ap := 'up_blocks.${ui}.attentions.${ji}'
				d_h = unet_batched_spatial_transformer_gpu(cfg, mut w, mut scope, ap, d_h,
					cur_ch, cur_h, cur_w, params.d_pos_ctx, params.pos_ctx_len,
					params.d_neg_ctx, params.neg_ctx_len, depth, params.loras_by_key,
					params.cross_kv_pos, params.cross_kv_neg, false, params.tome_ratio,
					stream)!
			}
		}
		if level > 0 {
			up_h := cur_h * 2
			up_w := cur_w * 2
			d_up := scope.alloc(checked_mul_u64(checked_mul_u64(u64(2 * cur_ch), u64(up_h))!,
				checked_mul_u64(u64(up_w), 2)!)!)!
			upsample2d_nearest_bf16(d_h, d_up, 2, cur_ch, cur_h, cur_w, 2, stream)!
			if down_h.len == 0 || down_w.len == 0 {
				return error('gpu_unet_forward_cfg_batched: skip underflow before up.${ui}')
			}
			d_al, al_h, al_w := maybe_crop_upsample_bf16_gpu(mut scope, d_up, 2, cur_ch, up_h,
				up_w, down_h.last(), down_w.last(), stream, 'unet_b2.up.${ui}')!
			d_uc, uc_c, uc_h, uc_w := unet_batched_conv2d_bf16(mut w, mut scope,
				'up_blocks.${ui}.upsample', d_al, al_h, al_w, 1, 1, 1, 1, unsafe { nil },
				stream)!
			d_h = d_uc
			cur_ch = uc_c
			cur_h = uc_h
			cur_w = uc_w
		}
	}
	if down_res.len != 0 {
		return error('gpu_unet_forward_cfg_batched: unconsumed skip connections (${down_res.len})')
	}

	// Final GroupNorm+SiLU and conv_out (n=2), then split into d_out_pos and d_out_neg.
	d_norm_out := unet_batched_groupnorm_gpu(mut w, mut scope, 'norm_out', d_h, cur_ch,
		cur_h * cur_w, cfg.num_groups, cfg.norm_eps, true, stream)!
	d_conv_out, oc, oh, ow := unet_batched_conv2d_bf16(mut w, mut scope, 'conv_out', d_norm_out,
		cur_h, cur_w, 1, 1, 1, 1, unsafe { nil }, stream)!
	if oc != cfg.out_channels || oh != params.height || ow != params.width {
		return error('gpu_unet_forward_cfg_batched: output shape ${oc}x${oh}x${ow} != expected ${cfg.out_channels}x${params.height}x${params.width}')
	}
	out_one := u64(oc) * u64(oh) * u64(ow)
	out_one_bytes := out_one * 2
	d2_check_rc(cuda.memcpy_async(params.d_out_pos, d_conv_out, out_one_bytes,
		cuda.cuda_memcpy_device_to_device, stream), 'unet_b2.conv_out.pos')!
	d2_check_rc(cuda.memcpy_async(params.d_out_neg, unet_bf16_slice(d_conv_out, out_one),
		out_one_bytes, cuda.cuda_memcpy_device_to_device, stream), 'unet_b2.conv_out.neg')!

	if params.d_nonfinite != unsafe { nil } {
		check_finite_bf16_accum(params.d_out_pos, i64(out_one), params.d_nonfinite, stream)!
		check_finite_bf16_accum(params.d_out_neg, i64(out_one), params.d_nonfinite, stream)!
	}
	unet_sync_promoted_cross_kv(&w, &prom_snap, ck_pos, ck_neg)
}
