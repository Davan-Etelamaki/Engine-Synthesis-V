module gpu_weights

import cuda
import math
import diffusion.core
import diffusion.cpu_arch_te

// AdapterGpuWeightPair holds a resident BF16 device weight/bias (or gamma/beta) pair.
struct AdapterGpuWeightPair {
	w voidptr
	b voidptr
}

// SpatialHintGpuResBlock holds pre-uploaded BF16 device weights for one spatial hint resblock.
struct SpatialHintGpuResBlock {
	has_sk_conv bool
	sk_conv     AdapterGpuWeightPair
	has_in_conv bool
	in_conv     AdapterGpuWeightPair
	block1      AdapterGpuWeightPair
	block2      AdapterGpuWeightPair
	has_block3  bool
	block3      AdapterGpuWeightPair
}

// SpatialHintGpuStage holds pre-uploaded BF16 device weights for one spatial hint stage.
struct SpatialHintGpuStage {
	resnets []SpatialHintGpuResBlock
}

// SpatialHintGpuWeights owns resident BF16 device weights for a SpatialHintAdapter.
pub struct SpatialHintGpuWeights {
mut:
	scope   GpuBufScope
	stream  cuda.Stream
	conv_in AdapterGpuWeightPair
	stages  []SpatialHintGpuStage
	valid   bool
}

// VisualEncoderGpuLayer holds pre-uploaded BF16 device weights for one ViT encoder block.
struct VisualEncoderGpuLayer {
	ln1 AdapterGpuWeightPair
	q   AdapterGpuWeightPair
	k   AdapterGpuWeightPair
	v   AdapterGpuWeightPair
	o   AdapterGpuWeightPair
	ln2 AdapterGpuWeightPair
	fc1 AdapterGpuWeightPair
	fc2 AdapterGpuWeightPair
}

// VisualEncoderGpuWeights owns resident BF16 device weights for a VisualEncoderWeights backbone.
pub struct VisualEncoderGpuWeights {
mut:
	scope       GpuBufScope
	stream      cuda.Stream
	patch       AdapterGpuWeightPair
	has_pre_ln  bool
	pre_ln      AdapterGpuWeightPair
	layers      []VisualEncoderGpuLayer
	has_post_ln bool
	post_ln     AdapterGpuWeightPair
	valid       bool
}

// ControlRankGpuPair holds pre-uploaded BF16 low-rank A/B device matrices for one LoRA target.
struct ControlRankGpuPair {
	a       voidptr
	b       voidptr
	rank    int
	in_dim  int
	out_dim int
}

// ControlRankGpuWeights owns resident BF16 device weights for a ControlRankAdapter.
pub struct ControlRankGpuWeights {
mut:
	scope  GpuBufScope
	stream cuda.Stream
	pairs  map[string]ControlRankGpuPair
	valid  bool
}

// AdapterGpuBatchUploader packs F32 host tensors to BF16, queues H2D memcpy_async
// transfers into a GpuBufScope, and synchronizes once on flush().
struct AdapterGpuBatchUploader {
mut:
	staging [][]u16
	stream  cuda.Stream
}

// adapter_f32_to_bf16_slice converts a host F32 slice into BF16 u16 values.
fn adapter_f32_to_bf16_slice(vals []f32) []u16 {
	mut out := []u16{len: vals.len}
	for i, v in vals {
		out[i] = gfl_f32_to_bf16(v)
	}
	return out
}

// spatial_hint_act_cuda_kind maps SpatialHintAct to cuda.diff_act_bf16 act_kind
// (0=SiLU, 1=GELU_tanh, 2=QuickGELU, 3=ReLU).
fn spatial_hint_act_cuda_kind(act cpu_arch_te.SpatialHintAct) int {
	return match act {
		.silu { 0 }
		.gelu_tanh { 1 }
		.relu { 3 }
	}
}

fn (mut u AdapterGpuBatchUploader) queue_f32_as_bf16(mut scope GpuBufScope, vals []f32) !voidptr {
	if vals.len == 0 {
		return unsafe { nil }
	}
	host_bf16 := adapter_f32_to_bf16_slice(vals)
	bytes := u64(vals.len) * 2
	d_ptr := scope.alloc(bytes)!
	if cuda.memcpy_async(d_ptr, voidptr(host_bf16.data), bytes, cuda.cuda_memcpy_host_to_device,
		u.stream) != 0 {
		return error('AdapterGpuBatchUploader: H2D memcpy_async failed (${vals.len} elems)')
	}
	u.staging << host_bf16
	return d_ptr
}

fn (mut u AdapterGpuBatchUploader) queue_pair(mut scope GpuBufScope, w []f32, b []f32) !AdapterGpuWeightPair {
	dw := u.queue_f32_as_bf16(mut scope, w)!
	db := u.queue_f32_as_bf16(mut scope, b)!
	return AdapterGpuWeightPair{
		w: dw
		b: db
	}
}

fn (mut u AdapterGpuBatchUploader) flush() ! {
	if u.staging.len == 0 {
		return
	}
	if cuda.stream_synchronize(u.stream) != 0 {
		u.staging.clear()
		return error('AdapterGpuBatchUploader: stream_synchronize failed')
	}
	u.staging.clear()
}

fn adapter_gpu_download_bf16_as_f32(dev_ptr voidptr, count int, stream cuda.Stream) ![]f32 {
	if count == 0 {
		return []f32{}
	}
	if dev_ptr == unsafe { nil } || cuda.stream_synchronize(stream) != 0 {
		return error('adapter_gpu_download_bf16_as_f32: nil ptr or sync failed')
	}
	mut host_bf16 := []u16{len: count}
	if cuda.memcpy_sync(voidptr(host_bf16.data), dev_ptr, u64(count) * 2,
		cuda.cuda_memcpy_device_to_host) != 0 {
		return error('adapter_gpu_download_bf16_as_f32: D2H copy failed')
	}
	mut out := []f32{len: count}
	for i, b in host_bf16 {
		out[i] = gfl_bf16_to_f32(b)
	}
	return out
}

fn adapter_gpu_apply_act_bf16(d_x voidptr, count int, act cpu_arch_te.SpatialHintAct, stream cuda.Stream) !voidptr {
	kind := spatial_hint_act_cuda_kind(act)
	if cuda.diff_act_bf16(d_x, d_x, i64(count), kind, stream) != 0 {
		return error('adapter_gpu_apply_act_bf16: diff_act_bf16 failed (act=${act})')
	}
	return d_x
}

fn adapter_gpu_linear_cached_bf16(mut scope GpuBufScope, d_x voidptr, pair AdapterGpuWeightPair, rows int, k_dim int, n_dim int, stream cuda.Stream) !voidptr {
	d_out := scope.alloc(u64(rows * n_dim) * 2)!
	if cuda.diff_linear_bf16(d_x, pair.w, pair.b, d_out, rows, k_dim, n_dim, stream) != 0 {
		return error('adapter_gpu_linear_cached_bf16: GEMM failed (${rows}x${k_dim}x${n_dim})')
	}
	return d_out
}

fn adapter_gpu_ln_cached_bf16(mut scope GpuBufScope, d_x voidptr, pair AdapterGpuWeightPair, rows int, dim int, eps f32, stream cuda.Stream) !voidptr {
	d_out := scope.alloc(u64(rows * dim) * 2)!
	if cuda.diff_layernorm_bf16(d_x, pair.w, pair.b, d_out, rows, dim, eps, stream) != 0 {
		return error('adapter_gpu_ln_cached_bf16: layernorm failed')
	}
	return d_out
}

fn adapter_gpu_conv2d_cached_bf16(mut scope GpuBufScope, d_x voidptr, pair AdapterGpuWeightPair, batch int, c_in int, hh int, ww int, c_out int, kh int, kw int, pad int, stream cuda.Stream) !voidptr {
	d_out := scope.alloc(u64(batch * c_out * hh * ww) * 2)!
	conv2d_bf16(d_x, pair.w, pair.b, d_out, batch, c_in, hh, ww, c_out, kh, kw, 1, 1, pad,
		pad, stream)!
	return d_out
}

// upload_spatial_hint_gpu_weights pre-uploads all SpatialHintAdapter weights and biases as
// resident BF16 device buffers with a single batch stream synchronization.
pub fn upload_spatial_hint_gpu_weights(adapter &cpu_arch_te.SpatialHintAdapter, stream cuda.Stream) !SpatialHintGpuWeights {
	cpu_arch_te.validate_spatial_hint_config(&adapter.config)!
	if adapter.conv_in_w.len == 0 || adapter.conv_in_b.len == 0 {
		return error('upload_spatial_hint_gpu_weights: empty conv_in weights')
	}
	mut scope := GpuBufScope{}
	mut uploader := AdapterGpuBatchUploader{
		stream: stream
	}
	mut committed := false
	defer {
		if !committed {
			if uploader.staging.len > 0 {
				core.sync_stream_log(stream, 'upload_spatial_hint_gpu_weights.rollback')
				uploader.staging.clear()
			}
			scope.free_all()
		}
	}
	conv_in := uploader.queue_pair(mut scope, adapter.conv_in_w, adapter.conv_in_b)!
	mut stages := []SpatialHintGpuStage{cap: adapter.stages.len}
	for s, st in adapter.stages {
		mut resnets := []SpatialHintGpuResBlock{cap: st.resnets.len}
		for r, rb in st.resnets {
			if rb.block1_w.len == 0 || rb.block1_b.len == 0 || rb.block2_w.len == 0
				|| rb.block2_b.len == 0 {
				return error('upload_spatial_hint_gpu_weights: empty block1/block2 at s${s}.r${r}')
			}
			sk_conv := if rb.has_sk_conv {
				if rb.sk_conv_w.len == 0 || rb.sk_conv_b.len == 0 {
					return error('upload_spatial_hint_gpu_weights: empty sk_conv at s${s}.r${r}')
				}
				uploader.queue_pair(mut scope, rb.sk_conv_w, rb.sk_conv_b)!
			} else {
				AdapterGpuWeightPair{}
			}
			in_conv := if rb.has_in_conv {
				if rb.in_conv_w.len == 0 || rb.in_conv_b.len == 0 {
					return error('upload_spatial_hint_gpu_weights: empty in_conv at s${s}.r${r}')
				}
				uploader.queue_pair(mut scope, rb.in_conv_w, rb.in_conv_b)!
			} else {
				AdapterGpuWeightPair{}
			}
			block1 := uploader.queue_pair(mut scope, rb.block1_w, rb.block1_b)!
			block2 := uploader.queue_pair(mut scope, rb.block2_w, rb.block2_b)!
			block3 := if rb.has_block3 {
				if rb.block3_w.len == 0 || rb.block3_b.len == 0 {
					return error('upload_spatial_hint_gpu_weights: empty block3 at s${s}.r${r}')
				}
				uploader.queue_pair(mut scope, rb.block3_w, rb.block3_b)!
			} else {
				AdapterGpuWeightPair{}
			}
			resnets << SpatialHintGpuResBlock{
				has_sk_conv: rb.has_sk_conv
				sk_conv:     sk_conv
				has_in_conv: rb.has_in_conv
				in_conv:     in_conv
				block1:      block1
				block2:      block2
				has_block3:  rb.has_block3
				block3:      block3
			}
		}
		stages << SpatialHintGpuStage{
			resnets: resnets
		}
	}
	uploader.flush()!
	committed = true
	return SpatialHintGpuWeights{
		scope:   scope
		stream:  stream
		conv_in: conv_in
		stages:  stages
		valid:   true
	}
}

// free synchronizes its stream and releases all resident device buffers owned by SpatialHintGpuWeights. Idempotent.
pub fn (mut c SpatialHintGpuWeights) free() {
	if c.scope.active != unsafe { nil } || c.scope.retired.len > 0 {
		core.sync_stream_log(c.stream, 'SpatialHintGpuWeights.free')
		c.scope.free_all()
	}
	c.stream = unsafe { nil }
	c.conv_in = AdapterGpuWeightPair{}
	c.stages.clear()
	c.valid = false
}

fn validate_spatial_hint_gpu_weights(adapter &cpu_arch_te.SpatialHintAdapter, cached &SpatialHintGpuWeights) ! {
	if !cached.valid || cached.conv_in.w == unsafe { nil } || cached.conv_in.b == unsafe { nil } {
		return error('spatial_hint_forward_cached_gpu_bf16: invalid or freed cached weights')
	}
	if cached.stages.len != adapter.stages.len {
		return error('spatial_hint_forward_cached_gpu_bf16: stage count mismatch')
	}
	for s, st in adapter.stages {
		cst := cached.stages[s]
		if cst.resnets.len != st.resnets.len {
			return error('spatial_hint_forward_cached_gpu_bf16: resnet count mismatch at stage ${s}')
		}
		for r, rb in st.resnets {
			crb := cst.resnets[r]
			if crb.has_sk_conv != rb.has_sk_conv || crb.has_in_conv != rb.has_in_conv
				|| crb.has_block3 != rb.has_block3 || crb.block1.w == unsafe { nil }
				|| crb.block1.b == unsafe { nil } || crb.block2.w == unsafe { nil }
				|| crb.block2.b == unsafe { nil } {
				return error('spatial_hint_forward_cached_gpu_bf16: cached resblock mismatch at s${s}.r${r}')
			}
			if crb.has_sk_conv && (crb.sk_conv.w == unsafe { nil } || crb.sk_conv.b == unsafe { nil }) {
				return error('spatial_hint_forward_cached_gpu_bf16: nil sk_conv at s${s}.r${r}')
			}
			if crb.has_in_conv && (crb.in_conv.w == unsafe { nil } || crb.in_conv.b == unsafe { nil }) {
				return error('spatial_hint_forward_cached_gpu_bf16: nil in_conv at s${s}.r${r}')
			}
			if crb.has_block3 && (crb.block3.w == unsafe { nil } || crb.block3.b == unsafe { nil }) {
				return error('spatial_hint_forward_cached_gpu_bf16: nil block3 at s${s}.r${r}')
			}
		}
	}
}

// spatial_hint_forward_cached_gpu_bf16 executes the spatial hint adapter using pre-uploaded
// resident BF16 device weights with zero per-forward weight conversions or weight H2D syncs.
pub fn spatial_hint_forward_cached_gpu_bf16(adapter &cpu_arch_te.SpatialHintAdapter, cached &SpatialHintGpuWeights, x []f32, batch int, height int, width int, d_nonfinite &int, stream cuda.Stream) ![]cpu_arch_te.SpatialHintFeatureMap {
	cfg := adapter.config
	cpu_arch_te.validate_spatial_hint_config(&cfg)!
	validate_spatial_hint_gpu_weights(adapter, cached)!
	if d_nonfinite == unsafe { nil } {
		return error('spatial_hint_forward_cached_gpu_bf16: d_nonfinite must be non-nil')
	}
	mut scope := GpuBufScope{}
	mut uploader := AdapterGpuBatchUploader{
		stream: stream
	}
	defer {
		core.sync_stream_log(stream, 'spatial_hint_forward_cached_gpu_bf16.defer')
		if uploader.staging.len > 0 {
			uploader.staging.clear()
		}
		scope.free_all()
	}
	unshuf, mut c, mut hh, mut ww := cpu_arch_te.pixel_unshuffle_nchw_f32(x, batch, cfg.in_channels,
		height, width, cfg.downscale_factor)!
	mut d_h := uploader.queue_f32_as_bf16(mut scope, unshuf)!
	uploader.flush()!
	c0 := cfg.channels[0]
	d_h = adapter_gpu_conv2d_cached_bf16(mut scope, d_h, cached.conv_in, batch, c, hh, ww,
		c0, 3, 3, 1, stream)!
	c = c0
	mut out_maps := []cpu_arch_te.SpatialHintFeatureMap{cap: adapter.stages.len}
	for s, st in adapter.stages {
		if st.downsample_before {
			hp := adapter_gpu_download_bf16_as_f32(d_h, batch * c * hh * ww, stream)!
			pooled, nh, nw := cpu_arch_te.adapter_avgpool2d_f32(hp, batch, c, hh, ww, 2)!
			d_h = uploader.queue_f32_as_bf16(mut scope, pooled)!
			uploader.flush()!
			hh = nh
			ww = nw
		}
		cst := cached.stages[s]
		for r, rb in st.resnets {
			crb := cst.resnets[r]
			d_sk_in := if rb.has_sk_conv {
				adapter_gpu_conv2d_cached_bf16(mut scope, d_h, crb.sk_conv, batch, c, hh,
					ww, rb.out_ch, 1, 1, 0, stream)!
			} else {
				unsafe { nil }
			}
			if rb.has_in_conv {
				ik := if rb.in_conv_k > 0 { rb.in_conv_k } else { 1 }
				ipad := ik / 2
				d_h = adapter_gpu_conv2d_cached_bf16(mut scope, d_h, crb.in_conv, batch,
					c, hh, ww, rb.out_ch, ik, ik, ipad, stream)!
				c = rb.out_ch
			}
			d_skip := if rb.has_sk_conv { d_sk_in } else { d_h }
			mut d_br := unsafe { nil }
			if rb.has_block3 {
				d_m1 := adapter_gpu_conv2d_cached_bf16(mut scope, d_h, crb.block1, batch,
					c, hh, ww, rb.mid_ch, 1, 1, 0, stream)!
				mut d_m2 := adapter_gpu_conv2d_cached_bf16(mut scope, d_m1, crb.block2, batch,
					rb.mid_ch, hh, ww, rb.mid_ch, 3, 3, 1, stream)!
				d_m2 = adapter_gpu_apply_act_bf16(d_m2, batch * rb.mid_ch * hh * ww, cfg.activation,
					stream)!
				d_br = adapter_gpu_conv2d_cached_bf16(mut scope, d_m2, crb.block3, batch,
					rb.mid_ch, hh, ww, rb.out_ch, 1, 1, 0, stream)!
			} else {
				pad := rb.ksize / 2
				mut d_b1 := adapter_gpu_conv2d_cached_bf16(mut scope, d_h, crb.block1, batch,
					c, hh, ww, rb.out_ch, rb.ksize, rb.ksize, pad, stream)!
				d_b1 = adapter_gpu_apply_act_bf16(d_b1, batch * rb.out_ch * hh * ww, cfg.activation,
					stream)!
				d_br = adapter_gpu_conv2d_cached_bf16(mut scope, d_b1, crb.block2, batch,
					rb.out_ch, hh, ww, rb.out_ch, rb.ksize, rb.ksize, pad, stream)!
			}
			elems := batch * rb.out_ch * hh * ww
			d_out := scope.alloc(u64(elems) * 2)!
			if cuda.diff_add_bias_bf16(d_skip, d_br, d_out, 1, elems, 0, f32(1.0), stream) != 0 {
				return error('spatial_hint_forward_cached_gpu_bf16: residual add failed')
			}
			d_h = d_out
		}
		elems := batch * c * hh * ww
		assert_finite_bf16(d_h, i64(elems), d_nonfinite, stream)!
		out_maps << cpu_arch_te.SpatialHintFeatureMap{
			data:     adapter_gpu_download_bf16_as_f32(d_h, elems, stream)!
			batch:    batch
			channels: c
			height:   hh
			width:    ww
		}
	}
	return out_maps
}

// spatial_hint_forward_gpu_bf16 executes the spatial hint adapter on device using
// cuda.diff_conv2d_bf16, cuda.diff_act_bf16, and cuda.diff_add_bias_bf16 with
// batch-uploaded BF16 weights and finite-output verification.
pub fn spatial_hint_forward_gpu_bf16(adapter &cpu_arch_te.SpatialHintAdapter, x []f32, batch int, height int, width int, d_nonfinite &int, stream cuda.Stream) ![]cpu_arch_te.SpatialHintFeatureMap {
	mut cached := upload_spatial_hint_gpu_weights(adapter, stream)!
	defer {
		cached.free()
	}
	return spatial_hint_forward_cached_gpu_bf16(adapter, &cached, x, batch, height, width,
		d_nonfinite, stream)
}

// upload_visual_encoder_gpu_weights pre-uploads all ViT visual encoder weights, biases,
// and LayerNorm parameters as resident BF16 device buffers with one batch sync.
pub fn upload_visual_encoder_gpu_weights(enc &cpu_arch_te.VisualEncoderWeights, stream cuda.Stream) !VisualEncoderGpuWeights {
	_ = cpu_arch_te.validate_visual_encoder_weights(enc)!
	mut scope := GpuBufScope{}
	mut uploader := AdapterGpuBatchUploader{
		stream: stream
	}
	mut committed := false
	defer {
		if !committed {
			if uploader.staging.len > 0 {
				core.sync_stream_log(stream, 'upload_visual_encoder_gpu_weights.rollback')
				uploader.staging.clear()
			}
			scope.free_all()
		}
	}
	patch := uploader.queue_pair(mut scope, enc.patch_w, enc.patch_b)!
	has_pre_ln := enc.pre_ln_w.len > 0
	pre_ln := if has_pre_ln {
		uploader.queue_pair(mut scope, enc.pre_ln_w, enc.pre_ln_b)!
	} else {
		AdapterGpuWeightPair{}
	}
	mut layers := []VisualEncoderGpuLayer{cap: enc.layers.len}
	for l in enc.layers {
		layers << VisualEncoderGpuLayer{
			ln1: uploader.queue_pair(mut scope, l.ln1_w, l.ln1_b)!
			q:   uploader.queue_pair(mut scope, l.q_w, l.q_b)!
			k:   uploader.queue_pair(mut scope, l.k_w, l.k_b)!
			v:   uploader.queue_pair(mut scope, l.v_w, l.v_b)!
			o:   uploader.queue_pair(mut scope, l.o_w, l.o_b)!
			ln2: uploader.queue_pair(mut scope, l.ln2_w, l.ln2_b)!
			fc1: uploader.queue_pair(mut scope, l.fc1_w, l.fc1_b)!
			fc2: uploader.queue_pair(mut scope, l.fc2_w, l.fc2_b)!
		}
	}
	has_post_ln := enc.post_ln_w.len > 0
	post_ln := if has_post_ln {
		uploader.queue_pair(mut scope, enc.post_ln_w, enc.post_ln_b)!
	} else {
		AdapterGpuWeightPair{}
	}
	uploader.flush()!
	committed = true
	return VisualEncoderGpuWeights{
		scope:       scope
		stream:      stream
		patch:       patch
		has_pre_ln:  has_pre_ln
		pre_ln:      pre_ln
		layers:      layers
		has_post_ln: has_post_ln
		post_ln:     post_ln
		valid:       true
	}
}

// free synchronizes its stream and releases all resident device buffers owned by VisualEncoderGpuWeights. Idempotent.
pub fn (mut c VisualEncoderGpuWeights) free() {
	if c.scope.active != unsafe { nil } || c.scope.retired.len > 0 {
		core.sync_stream_log(c.stream, 'VisualEncoderGpuWeights.free')
		c.scope.free_all()
	}
	c.stream = unsafe { nil }
	c.patch = AdapterGpuWeightPair{}
	c.pre_ln = AdapterGpuWeightPair{}
	c.post_ln = AdapterGpuWeightPair{}
	c.layers.clear()
	c.has_pre_ln = false
	c.has_post_ln = false
	c.valid = false
}

fn validate_visual_encoder_gpu_weights(enc &cpu_arch_te.VisualEncoderWeights, cached &VisualEncoderGpuWeights) ! {
	if !cached.valid || cached.patch.w == unsafe { nil } || cached.patch.b == unsafe { nil } {
		return error('visual_encoder_forward_cached_gpu_bf16: invalid or freed cached weights')
	}
	if cached.layers.len != enc.layers.len || cached.has_pre_ln != (enc.pre_ln_w.len > 0)
		|| cached.has_post_ln != (enc.post_ln_w.len > 0) {
		return error('visual_encoder_forward_cached_gpu_bf16: cached layer/LN layout mismatch')
	}
}

// visual_encoder_forward_cached_gpu_bf16 executes the ViT visual encoder using pre-uploaded
// resident BF16 device weights with zero per-forward weight conversions or weight H2D syncs.
pub fn visual_encoder_forward_cached_gpu_bf16(enc &cpu_arch_te.VisualEncoderWeights, cached &VisualEncoderGpuWeights, image []f32, d_nonfinite &int, stream cuda.Stream) !([]f32, int) {
	seq_len := cpu_arch_te.validate_visual_encoder_weights(enc)!
	validate_visual_encoder_gpu_weights(enc, cached)!
	cfg := enc.config
	if d_nonfinite == unsafe { nil } {
		return error('visual_encoder_forward_cached_gpu_bf16: d_nonfinite must be non-nil')
	}
	mut scope := GpuBufScope{}
	mut uploader := AdapterGpuBatchUploader{
		stream: stream
	}
	defer {
		core.sync_stream_log(stream, 'visual_encoder_forward_cached_gpu_bf16.defer')
		if uploader.staging.len > 0 {
			uploader.staging.clear()
		}
		scope.free_all()
	}
	d := cfg.embed_dim
	head_dim := d / cfg.num_heads
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	grid := cfg.image_size / cfg.patch_size
	n_patches := grid * grid
	d_img := uploader.queue_f32_as_bf16(mut scope, image)!
	uploader.flush()!
	d_patches := scope.alloc(u64(d * n_patches) * 2)!
	conv2d_bf16(d_img, cached.patch.w, cached.patch.b, d_patches, 1, cfg.in_channels,
		cfg.image_size, cfg.image_size, d, cfg.patch_size, cfg.patch_size, cfg.patch_size,
		cfg.patch_size, 0, 0, stream)!
	patches_h := adapter_gpu_download_bf16_as_f32(d_patches, d * n_patches, stream)!
	mut h_init := []f32{len: seq_len * d}
	for i := 0; i < d; i++ {
		h_init[i] = enc.cls_token[i] + enc.pos_embed[i]
	}
	for p := 0; p < n_patches; p++ {
		for c := 0; c < d; c++ {
			h_init[(p + 1) * d + c] = patches_h[c * n_patches + p] + enc.pos_embed[(p + 1) * d + c]
		}
	}
	mut d_h := uploader.queue_f32_as_bf16(mut scope, h_init)!
	uploader.flush()!
	if cached.has_pre_ln {
		d_h = adapter_gpu_ln_cached_bf16(mut scope, d_h, cached.pre_ln, seq_len, d, cfg.eps,
			stream)!
	}
	act_kind := if cfg.quick_gelu { 2 } else { 1 }
	for l in cached.layers {
		d_n1 := adapter_gpu_ln_cached_bf16(mut scope, d_h, l.ln1, seq_len, d, cfg.eps,
			stream)!
		d_q := adapter_gpu_linear_cached_bf16(mut scope, d_n1, l.q, seq_len, d, d, stream)!
		d_k := adapter_gpu_linear_cached_bf16(mut scope, d_n1, l.k, seq_len, d, d, stream)!
		d_v := adapter_gpu_linear_cached_bf16(mut scope, d_n1, l.v, seq_len, d, d, stream)!
		d_attn := scope.alloc(u64(seq_len * d) * 2)!
		if cuda.diff_gqa_sdpa_bf16(d_q, d_k, d_v, d_attn, seq_len, seq_len, cfg.num_heads,
			cfg.num_heads, head_dim, 0, sm_scale, stream) != 0 {
			return error('visual_encoder_forward_cached_gpu_bf16: sdpa failed')
		}
		d_aout := adapter_gpu_linear_cached_bf16(mut scope, d_attn, l.o, seq_len, d, d,
			stream)!
		if cuda.diff_add_bias_bf16(d_h, d_aout, d_h, seq_len, d, 0, f32(1.0), stream) != 0 {
			return error('visual_encoder_forward_cached_gpu_bf16: attn residual failed')
		}
		d_n2 := adapter_gpu_ln_cached_bf16(mut scope, d_h, l.ln2, seq_len, d, cfg.eps,
			stream)!
		d_mid := adapter_gpu_linear_cached_bf16(mut scope, d_n2, l.fc1, seq_len, d, cfg.mlp_dim,
			stream)!
		if cuda.diff_act_bf16(d_mid, d_mid, i64(seq_len * cfg.mlp_dim), act_kind, stream) != 0 {
			return error('visual_encoder_forward_cached_gpu_bf16: mlp act failed')
		}
		d_mout := adapter_gpu_linear_cached_bf16(mut scope, d_mid, l.fc2, seq_len, cfg.mlp_dim,
			d, stream)!
		if cuda.diff_add_bias_bf16(d_h, d_mout, d_h, seq_len, d, 0, f32(1.0), stream) != 0 {
			return error('visual_encoder_forward_cached_gpu_bf16: mlp residual failed')
		}
	}
	if cached.has_post_ln {
		d_h = adapter_gpu_ln_cached_bf16(mut scope, d_h, cached.post_ln, seq_len, d, cfg.eps,
			stream)!
	}
	assert_finite_bf16(d_h, i64(seq_len * d), d_nonfinite, stream)!
	return adapter_gpu_download_bf16_as_f32(d_h, seq_len * d, stream)!, seq_len
}

// visual_encoder_forward_gpu_bf16 executes the ViT visual encoder on GPU BF16 kernels
// with batch-uploaded resident weights.
pub fn visual_encoder_forward_gpu_bf16(enc &cpu_arch_te.VisualEncoderWeights, image []f32, d_nonfinite &int, stream cuda.Stream) !([]f32, int) {
	mut cached := upload_visual_encoder_gpu_weights(enc, stream)!
	defer {
		cached.free()
	}
	return visual_encoder_forward_cached_gpu_bf16(enc, &cached, image, d_nonfinite, stream)
}

// decoupled_cross_attention_gpu_bf16 executes decoupled cross-attention via
// cuda.diff_gqa_sdpa_bf16 and cuda.diff_add_bias_bf16 with batched H2D upload
// and finite-output checks.
pub fn decoupled_cross_attention_gpu_bf16(q []f32, k_txt []f32, v_txt []f32, k_ip []f32, v_ip []f32, q_len int, txt_len int, ip_len int, num_heads int, head_dim int, ip_scale f32, d_nonfinite &int, stream cuda.Stream) ![]f32 {
	if !core.is_finite_f32(ip_scale) || d_nonfinite == unsafe { nil } {
		return error('decoupled_cross_attention_gpu_bf16: invalid scale or nil d_nonfinite')
	}
	if q_len <= 0 || txt_len <= 0 || ip_len <= 0 || num_heads <= 0 || head_dim <= 0 {
		return error('decoupled_cross_attention_gpu_bf16: invalid dims')
	}
	mut scope := GpuBufScope{}
	mut uploader := AdapterGpuBatchUploader{
		stream: stream
	}
	defer {
		core.sync_stream_log(stream, 'decoupled_cross_attention_gpu_bf16.defer')
		if uploader.staging.len > 0 {
			uploader.staging.clear()
		}
		scope.free_all()
	}
	hidden := num_heads * head_dim
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	d_q := uploader.queue_f32_as_bf16(mut scope, q)!
	d_kt := uploader.queue_f32_as_bf16(mut scope, k_txt)!
	d_vt := uploader.queue_f32_as_bf16(mut scope, v_txt)!
	mut d_ki := unsafe { nil }
	mut d_vi := unsafe { nil }
	if ip_scale != 0.0 {
		d_ki = uploader.queue_f32_as_bf16(mut scope, k_ip)!
		d_vi = uploader.queue_f32_as_bf16(mut scope, v_ip)!
	}
	uploader.flush()!
	d_out := scope.alloc(u64(q_len * hidden) * 2)!
	if cuda.diff_gqa_sdpa_bf16(d_q, d_kt, d_vt, d_out, q_len, txt_len, num_heads,
		num_heads, head_dim, 0, sm_scale, stream) != 0 {
		return error('decoupled_cross_attention_gpu_bf16: text sdpa failed')
	}
	if ip_scale != 0.0 {
		d_ip := scope.alloc(u64(q_len * hidden) * 2)!
		if cuda.diff_gqa_sdpa_bf16(d_q, d_ki, d_vi, d_ip, q_len, ip_len, num_heads,
			num_heads, head_dim, 0, sm_scale, stream) != 0 {
			return error('decoupled_cross_attention_gpu_bf16: visual sdpa failed')
		}
		if cuda.diff_add_bias_bf16(d_out, d_ip, d_out, q_len, hidden, 0, ip_scale, stream) != 0 {
			return error('decoupled_cross_attention_gpu_bf16: combine failed')
		}
	}
	assert_finite_bf16(d_out, i64(q_len * hidden), d_nonfinite, stream)!
	return adapter_gpu_download_bf16_as_f32(d_out, q_len * hidden, stream)!
}

fn queue_control_rank_pair(mut uploader AdapterGpuBatchUploader, mut scope GpuBufScope, key string, layer core.RuntimeLoraLayer) !ControlRankGpuPair {
	if layer.rank <= 0 || layer.in_dim <= 0 || layer.out_dim <= 0 || layer.a_weights.len == 0
		|| layer.b_weights.len == 0 {
		return error('queue_control_rank_pair: invalid LoRA weights for ${key}')
	}
	d_a := uploader.queue_f32_as_bf16(mut scope, layer.a_weights)!
	d_b := uploader.queue_f32_as_bf16(mut scope, layer.b_weights)!
	return ControlRankGpuPair{
		a:       d_a
		b:       d_b
		rank:    layer.rank
		in_dim:  layer.in_dim
		out_dim: layer.out_dim
	}
}

// upload_control_rank_gpu_weights pre-uploads all Control-LoRA A/B matrices in adapter as
// resident BF16 device buffers with a single batch stream synchronization.
pub fn upload_control_rank_gpu_weights(adapter &cpu_arch_te.ControlRankAdapter, stream cuda.Stream) !ControlRankGpuWeights {
	mut scope := GpuBufScope{}
	mut uploader := AdapterGpuBatchUploader{
		stream: stream
	}
	mut committed := false
	defer {
		if !committed {
			if uploader.staging.len > 0 {
				core.sync_stream_log(stream, 'upload_control_rank_gpu_weights.rollback')
				uploader.staging.clear()
			}
			scope.free_all()
		}
	}
	mut pairs := map[string]ControlRankGpuPair{}
	for key, layer in adapter.lora_layers {
		pairs[key] = queue_control_rank_pair(mut uploader, mut scope, key, layer)!
	}
	uploader.flush()!
	committed = true
	return ControlRankGpuWeights{
		scope:  scope
		stream: stream
		pairs:  pairs
		valid:  true
	}
}

// free synchronizes its stream and releases all resident device buffers owned by ControlRankGpuWeights. Idempotent.
pub fn (mut c ControlRankGpuWeights) free() {
	if c.scope.active != unsafe { nil } || c.scope.retired.len > 0 {
		core.sync_stream_log(c.stream, 'ControlRankGpuWeights.free')
		c.scope.free_all()
	}
	c.stream = unsafe { nil }
	c.pairs.clear()
	c.valid = false
}

fn control_rank_apply_pair_gpu_bf16(cp ControlRankGpuPair, scale f32, x []f32, base_out []f32, rows int, in_dim int, out_dim int, d_nonfinite &int, stream cuda.Stream) ![]f32 {
	if rows <= 0 || in_dim <= 0 || out_dim <= 0 || x.len != rows * in_dim
		|| base_out.len != rows * out_dim {
		return error('control_rank_apply_pair_gpu_bf16: invalid tensor dims')
	}
	if cp.a == unsafe { nil } || cp.b == unsafe { nil } || cp.in_dim != in_dim
		|| cp.out_dim != out_dim || cp.rank <= 0 {
		return error('control_rank_apply_pair_gpu_bf16: cached LoRA pair mismatch')
	}
	mut scope := GpuBufScope{}
	mut uploader := AdapterGpuBatchUploader{
		stream: stream
	}
	defer {
		core.sync_stream_log(stream, 'control_rank_apply_pair_gpu_bf16.defer')
		if uploader.staging.len > 0 {
			uploader.staging.clear()
		}
		scope.free_all()
	}
	d_x := uploader.queue_f32_as_bf16(mut scope, x)!
	d_out := uploader.queue_f32_as_bf16(mut scope, base_out)!
	uploader.flush()!
	tmp_elems := core.checked_mul_u64(u64(rows), u64(cp.rank))!
	tmp_bytes := core.checked_mul_u64(tmp_elems, u64(4))!
	d_tmp := scope.alloc(tmp_bytes)!
	rc_l := cuda.diff_lora_apply_bf16_checked(d_x, d_out, cp.a, cp.b, d_tmp, tmp_bytes, i32(rows),
		i32(in_dim), i32(out_dim), i32(cp.rank), scale, stream)
	if rc_l != 0 {
		return error('control_rank_apply_pair_gpu_bf16: diff_lora_apply_bf16_checked failed rc=${rc_l}')
	}
	assert_finite_bf16(d_out, i64(rows * out_dim), d_nonfinite, stream)!
	return adapter_gpu_download_bf16_as_f32(d_out, rows * out_dim, stream)!
}

// control_rank_apply_delta_cached_gpu_bf16 applies one Control-LoRA delta using pre-uploaded
// resident BF16 A/B device matrices with finite-output checking.
pub fn control_rank_apply_delta_cached_gpu_bf16(adapter &cpu_arch_te.ControlRankAdapter, cached &ControlRankGpuWeights, target_key string, x []f32, base_out []f32, rows int, in_dim int, out_dim int, scale_mult f32, d_nonfinite &int, stream cuda.Stream) ![]f32 {
	if !core.is_finite_f32(scale_mult) || d_nonfinite == unsafe { nil } {
		return error('control_rank_apply_delta_cached_gpu_bf16: invalid scale or nil d_nonfinite')
	}
	if !cached.valid {
		return error('control_rank_apply_delta_cached_gpu_bf16: invalid or freed cached weights')
	}
	base := adapter.lora_layers[target_key] or {
		return error('control_rank_apply_delta_cached_gpu_bf16: unknown target_key ${target_key}')
	}
	cp := cached.pairs[target_key] or {
		return error('control_rank_apply_delta_cached_gpu_bf16: missing cached target_key ${target_key}')
	}
	if base.in_dim != in_dim || base.out_dim != out_dim || base.rank != cp.rank {
		return error('control_rank_apply_delta_cached_gpu_bf16: dim mismatch for ${target_key}')
	}
	if scale_mult == 0.0 || base.scale == 0.0 {
		return base_out.clone()
	}
	return control_rank_apply_pair_gpu_bf16(cp, base.scale * scale_mult, x, base_out,
		rows, in_dim, out_dim, d_nonfinite, stream)
}

// control_rank_apply_delta_gpu_bf16 applies one Control-LoRA delta on device via
// cuda.diff_lora_apply_bf16 with batched H2D upload and finite-output checking.
pub fn control_rank_apply_delta_gpu_bf16(adapter &cpu_arch_te.ControlRankAdapter, target_key string, x []f32, base_out []f32, rows int, in_dim int, out_dim int, scale_mult f32, d_nonfinite &int, stream cuda.Stream) ![]f32 {
	if !core.is_finite_f32(scale_mult) || d_nonfinite == unsafe { nil } {
		return error('control_rank_apply_delta_gpu_bf16: invalid scale or nil d_nonfinite')
	}
	base := adapter.lora_layers[target_key] or {
		return error('control_rank_apply_delta_gpu_bf16: unknown target_key ${target_key}')
	}
	if base.in_dim != in_dim || base.out_dim != out_dim {
		return error('control_rank_apply_delta_gpu_bf16: dim mismatch for ${target_key}')
	}
	if scale_mult == 0.0 || base.scale == 0.0 {
		return base_out.clone()
	}
	mut w_scope := GpuBufScope{}
	mut uploader := AdapterGpuBatchUploader{
		stream: stream
	}
	defer {
		core.sync_stream_log(stream, 'control_rank_apply_delta_gpu_bf16.defer')
		if uploader.staging.len > 0 {
			uploader.staging.clear()
		}
		w_scope.free_all()
	}
	cp := queue_control_rank_pair(mut uploader, mut w_scope, target_key, base)!
	uploader.flush()!
	return control_rank_apply_pair_gpu_bf16(cp, base.scale * scale_mult, x, base_out,
		rows, in_dim, out_dim, d_nonfinite, stream)
}

// apply_t2i_adapter_gpu_bf16 runs the spatial hint adapter on GPU BF16 kernels and
// injects scale-weighted residuals into matching UNet encoder feature maps in-place.
pub fn apply_t2i_adapter_gpu_bf16(adapter &cpu_arch_te.SpatialHintAdapter, hint []f32, batch int, height int, width int, mut unet_features [][]f32, scale f32, d_nonfinite &int, stream cuda.Stream) ![]cpu_arch_te.SpatialHintFeatureMap {
	fmaps := spatial_hint_forward_gpu_bf16(adapter, hint, batch, height, width, d_nonfinite,
		stream)!
	cpu_arch_te.inject_spatial_hint_residuals_f32(mut unet_features, fmaps, scale)!
	return fmaps
}

// apply_ip_adapter_gpu_bf16 encodes the reference image on GPU BF16 kernels, projects
// visual tokens and layer K_ip/V_ip projections, and runs decoupled cross-attention on GPU.
pub fn apply_ip_adapter_gpu_bf16(enc &cpu_arch_te.VisualEncoderWeights, adapter &cpu_arch_te.VisualConditionAdapter, image []f32, layer_idx int, q []f32, k_txt []f32, v_txt []f32, q_len int, txt_len int, num_heads int, head_dim int, ip_scale f32, d_nonfinite &int, stream cuda.Stream) ![]f32 {
	if !core.is_finite_f32(ip_scale) {
		return error('apply_ip_adapter_gpu_bf16: non-finite ip_scale=${ip_scale}')
	}
	if ip_scale == 0.0 {
		return decoupled_cross_attention_gpu_bf16(q, k_txt, v_txt, []f32{}, []f32{}, q_len,
			txt_len, 1, num_heads, head_dim, 0.0, d_nonfinite, stream)
	}
	v_out, v_seq := visual_encoder_forward_gpu_bf16(enc, image, d_nonfinite, stream)!
	clip_dim := adapter.proj_config.clip_dim
	embeds, embed_seq := if adapter.proj_config.kind == .linear {
		if v_out.len < clip_dim {
			return error('apply_ip_adapter_gpu_bf16: encoder output shorter than clip_dim=${clip_dim}')
		}
		v_out[0..clip_dim].clone(), 1
	} else {
		v_out, v_seq
	}
	tokens, num_tokens := cpu_arch_te.visual_project_tokens_cpu_f32(adapter, embeds, embed_seq)!
	k_ip, v_ip := cpu_arch_te.visual_project_kv_cpu_f32(adapter, layer_idx, tokens, num_tokens)!
	return decoupled_cross_attention_gpu_bf16(q, k_txt, v_txt, k_ip, v_ip, q_len, txt_len,
		num_tokens, num_heads, head_dim, ip_scale, d_nonfinite, stream)
}

// apply_control_rank_gpu_bf16 applies one Control-LoRA target delta on GPU, reusing cached
// resident BF16 A/B device matrices when provided (nil triggers uncached upload-per-call).
pub fn apply_control_rank_gpu_bf16(adapter &cpu_arch_te.ControlRankAdapter, cached &ControlRankGpuWeights, target_key string, x []f32, base_out []f32, rows int, in_dim int, out_dim int, scale_mult f32, d_nonfinite &int, stream cuda.Stream) ![]f32 {
	if cached != unsafe { nil } {
		return control_rank_apply_delta_cached_gpu_bf16(adapter, cached, target_key, x,
			base_out, rows, in_dim, out_dim, scale_mult, d_nonfinite, stream)
	}
	return control_rank_apply_delta_gpu_bf16(adapter, target_key, x, base_out, rows, in_dim,
		out_dim, scale_mult, d_nonfinite, stream)
}

// apply_control_rank_batch_gpu_bf16 pre-uploads all Control-LoRA A/B weights once onto
// device and applies each target delta using the resident BF16 cache.
pub fn apply_control_rank_batch_gpu_bf16(adapter &cpu_arch_te.ControlRankAdapter, target_keys []string, xs [][]f32, base_outs [][]f32, rows []int, in_dims []int, out_dims []int, scale_mult f32, d_nonfinite &int, stream cuda.Stream) ![][]f32 {
	n := target_keys.len
	if xs.len != n || base_outs.len != n || rows.len != n || in_dims.len != n
		|| out_dims.len != n {
		return error('apply_control_rank_batch_gpu_bf16: mismatched batch slice lengths')
	}
	if n == 0 {
		return [][]f32{}
	}
	mut cached := upload_control_rank_gpu_weights(adapter, stream)!
	defer {
		cached.free()
	}
	mut outs := [][]f32{cap: n}
	for i := 0; i < n; i++ {
		outs << control_rank_apply_delta_cached_gpu_bf16(adapter, &cached, target_keys[i],
			xs[i], base_outs[i], rows[i], in_dims[i], out_dims[i], scale_mult, d_nonfinite,
			stream)!
	}
	return outs
}
