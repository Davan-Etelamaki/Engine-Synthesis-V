module diffusion

import cuda
import os

// Bounded host staging buffer size (4 MiB) used for streaming chunked H2D uploads.
pub const gpu_weights_chunk_bytes = u64(4 * 1024 * 1024)

// Default row count used when sizing reusable EXL3 dequantization scratch space.
pub const gpu_weights_default_workspace_rows = 1

// Upper bound (16 MiB) for the reusable BF16<->F16 cast buffer in model workspace.
pub const gpu_weights_max_cast_bytes = u64(16 * 1024 * 1024)

// GpuTensorBuf owns one device-resident dense tensor allocation.
pub struct GpuTensorBuf {
pub:
	name    string
	dev_ptr voidptr
	bytes   u64
	dtype   string
	shape   []i64
}

// GpuExl3Layer owns the device-resident trellis, suh, and svh buffers for one
// EXL3 quantized linear layer.
pub struct GpuExl3Layer {
pub:
	name         string
	trellis      voidptr
	suh          voidptr
	svh          voidptr
	in_features  int
	out_features int
	bits         int
	codebook_id  int
	total_bytes  u64
}

// GpuSvdQuantLayer references or owns device-resident INT4 packed weights,
// per-group FP32 scales, optional asymmetric zero-points, and optional BF16
// low-rank residual factors (L1: [K, rank], L2: [rank, N]).
pub struct GpuSvdQuantLayer {
pub:
	name         string
	w_packed     &u8  = unsafe { nil }
	w_scale      &f32 = unsafe { nil }
	w_zero       &f32 = unsafe { nil }
	l1_bf16      voidptr
	l2_bf16      voidptr
	bias_bf16    voidptr
	in_features  int
	out_features int
	group_size   int
	rank         int
	symmetric    bool = true
	total_bytes  u64
	owns_buffers bool
}

// GpuModelWeights holds all device-resident EXL3 layers, dense tensors, and the
// bounded reusable workspace buffer for a loaded diffusion component or checkpoint.
pub struct GpuModelWeights {
pub mut:
	arch                DiffusionArch
	exl3_layers         map[string]GpuExl3Layer
	svdquant_layers     map[string]GpuSvdQuantLayer
	dense_tensors       map[string]GpuTensorBuf
	total_vram_bytes    u64
	workspace_ptr        voidptr
	workspace_bytes      u64
	exl3_had_cache_bytes u64
	fp8_scale_buf       voidptr
	fp8_scale_bytes     u64
	fp8_unit_cached     bool
	fp8_stream          cuda.Stream
	allow_unscaled_fp8  bool
	use_native_fp8_gemm bool
	svdquant_group_size int
	bf16_cache          map[string]GpuTensorBuf
	fp8_row_scale_cache map[string]GpuTensorBuf
	pos_embed_cache     map[string]GpuTensorBuf
	t5_rel_bias_cache   map[string]GpuTensorBuf
}

struct ChunkSpan {
	file_offset u64
	dst_offset  u64
	length      u64
}

fn checked_add_u64(a u64, b u64) !u64 {
	if a > max_u64 - b {
		return error('u64 overflow: ${a} + ${b}')
	}
	return a + b
}

fn checked_mul_u64(a u64, b u64) !u64 {
	if a != 0 && b > max_u64 / a {
		return error('u64 overflow: ${a} * ${b}')
	}
	return a * b
}

fn gpu_dtype_byte_size(dtype string) !u64 {
	return match dtype {
		'F32', 'I32', 'U32' { u64(4) }
		'F16', 'BF16', 'I16', 'U16' { u64(2) }
		'F64', 'I64', 'U64' { u64(8) }
		'U8', 'I8', 'BOOL', 'F8_E4M3', 'F8_E5M2', 'FP8' { u64(1) }
		else { error('unsupported safetensors dtype for GPU upload: ${dtype}') }
	}
}

fn validate_safetensors_tensor_bytes(info &SafetensorsTensorInfo) !u64 {
	elem_bytes := gpu_dtype_byte_size(info.dtype)!
	mut elem_count := u64(1)
	for d in info.shape {
		if d < 0 {
			return error('negative tensor dimension ${d} for ${info.name}')
		}
		elem_count = checked_mul_u64(elem_count, u64(d))!
	}
	expected := checked_mul_u64(elem_count, elem_bytes)!
	if info.length != expected {
		return error('tensor ${info.name} byte size mismatch: header=${info.length} expected=${expected}')
	}
	return info.length
}

fn compute_chunk_spans(base_file_offset u64, total_bytes u64, chunk_bytes u64) ![]ChunkSpan {
	if chunk_bytes == 0 {
		return error('chunk_bytes must be > 0')
	}
	_ = checked_add_u64(base_file_offset, total_bytes)!
	if total_bytes == 0 {
		return []ChunkSpan{}
	}
	num_chunks := (total_bytes + chunk_bytes - 1) / chunk_bytes
	mut spans := []ChunkSpan{cap: int(num_chunks)}
	mut dst_off := u64(0)
	for dst_off < total_bytes {
		rem := total_bytes - dst_off
		span_len := if rem < chunk_bytes { rem } else { chunk_bytes }
		spans << ChunkSpan{
			file_offset: base_file_offset + dst_off
			dst_offset:  dst_off
			length:      span_len
		}
		dst_off += span_len
	}
	return spans
}

fn compute_bounded_cast_bytes(max_bf16_bytes u64) u64 {
	if max_bf16_bytes > gpu_weights_max_cast_bytes {
		return gpu_weights_max_cast_bytes
	}
	return max_bf16_bytes
}

fn compute_exl3_workspace_bytes(descs []Exl3LinearDesc, max_bf16_bytes u64, rows int) !u64 {
	if rows <= 0 {
		return error('workspace rows must be > 0, got ${rows}')
	}
	mut max_scratch := u64(0)
	for d in descs {
		if d.in_features <= 0 || d.out_features <= 0 {
			continue
		}
		work_x := checked_mul_u64(checked_mul_u64(u64(rows), u64(d.in_features))!, u64(2))!
		w_f16 := checked_mul_u64(checked_mul_u64(u64(d.in_features), u64(d.out_features))!,
			u64(2))!
		s := checked_add_u64(work_x, w_f16)!
		if s > max_scratch {
			max_scratch = s
		}
	}
	cast_bytes := compute_bounded_cast_bytes(max_bf16_bytes)
	return checked_add_u64(max_scratch, cast_bytes)
}

fn is_bf16_dtype(dtype string) bool {
	return dtype.to_upper() == 'BF16'
}

fn read_exact_into(mut f os.File, mut dst []u8) ! {
	mut got := 0
	for got < dst.len {
		n := f.read(mut dst[got..])!
		if n <= 0 {
			return error('unexpected EOF after ${got}/${dst.len} bytes')
		}
		got += n
	}
}

fn stream_bytes_to_gpu(mut f os.File, file_offset u64, num_bytes u64, mut stage []u8, stream cuda.Stream) !voidptr {
	if num_bytes == 0 {
		return unsafe { nil }
	}
	if stage.len == 0 {
		return error('host staging buffer must not be empty')
	}
	if file_offset > u64(max_i64) {
		return error('file offset exceeds i64 range: ${file_offset}')
	}
	spans := compute_chunk_spans(file_offset, num_bytes, u64(stage.len))!
	dev_ptr := cuda.malloc_device(num_bytes)!
	f.seek(i64(file_offset), .start) or {
		cuda.free_device(dev_ptr)
		return err
	}
	for span in spans {
		chunk_len := int(span.length)
		read_exact_into(mut f, mut stage[..chunk_len]) or {
			cuda.free_device(dev_ptr)
			return err
		}
		dst := unsafe { voidptr(u64(dev_ptr) + span.dst_offset) }
		src := unsafe { voidptr(stage.data) }
		rc := cuda.memcpy_async(dst, src, span.length, cuda.cuda_memcpy_host_to_device,
			stream)
		if rc != 0 {
			cuda.free_device(dev_ptr)
			return error('cudaMemcpyAsync H2D failed (offset=${span.dst_offset}, bytes=${span.length}): rc=${rc}')
		}
		rc_sync := cuda.stream_synchronize(stream)
		if rc_sync != 0 {
			cuda.free_device(dev_ptr)
			return error('cudaStreamSynchronize failed during chunked upload: rc=${rc_sync}')
		}
	}
	return dev_ptr
}

fn stream_tensor_to_gpu(mut f os.File, hdr &SafetensorsHeader, key string, mut stage []u8, stream cuda.Stream) !GpuTensorBuf {
	info := hdr.tensors[key] or {
		return error('tensor ${key} not found in ${hdr.path}')
	}
	byte_len := validate_safetensors_tensor_bytes(&info)!
	abs_off := checked_add_u64(hdr.data_offset, info.offset)!
	end_off := checked_add_u64(abs_off, byte_len)!
	if end_off > hdr.file_size {
		return error('tensor ${key} extends past EOF (${end_off} > ${hdr.file_size}): ${hdr.path}')
	}
	dev_ptr := stream_bytes_to_gpu(mut f, abs_off, byte_len, mut stage, stream)!
	return GpuTensorBuf{
		name:    key
		dev_ptr: dev_ptr
		bytes:   byte_len
		dtype:   info.dtype
		shape:   info.shape.clone()
	}
}

fn rollback_gpu_load(mut w GpuModelWeights, mut extra_ptrs []voidptr) {
	for p in extra_ptrs {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
	extra_ptrs.clear()
	free_gpu_weights(mut w)
}

fn resolve_manifest_tensor_key(hdr &SafetensorsHeader, preferred string, fallback string) !string {
	if preferred in hdr.tensors {
		return preferred
	}
	if fallback in hdr.tensors {
		return fallback
	}
	return error('missing EXL3 tensor key (${preferred} or ${fallback}) in ${hdr.path}')
}

fn upload_dense_file_to_gpu(path string, hdr &SafetensorsHeader, keys []string, mut w GpuModelWeights, mut stage []u8, cur_max_bf16 u64, stream cuda.Stream) !u64 {
	mut max_bf16 := cur_max_bf16
	if keys.len == 0 {
		return max_bf16
	}
	mut f := os.open(path)!
	defer {
		f.close()
	}
	for key in keys {
		buf := stream_tensor_to_gpu(mut f, hdr, key, mut stage, stream)!
		if is_bf16_dtype(buf.dtype) && buf.bytes > max_bf16 {
			max_bf16 = buf.bytes
		}
		w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, buf.bytes) or {
			cuda.free_device(buf.dev_ptr)
			return err
		}
		w.dense_tensors[key] = buf
	}
	return max_bf16
}

// detect_unscaled_fp8_policy returns true only when a safetensors header
// explicitly declares unscaled FP8 weights via metadata or matches the verified
// RealFlux EXL3 flux1 format (F8_E4M3 non-trellis weights with zero scale tensors).
fn detect_unscaled_fp8_policy(hdr &SafetensorsHeader) bool {
	if pol := hdr.metadata['allow_unscaled_fp8'] {
		if pol.trim_space().to_lower() == 'true' {
			return true
		}
	}
	if mode := hdr.metadata['fp8_scale_mode'] {
		if mode.trim_space().to_lower() == 'unscaled' {
			return true
		}
	}
	exl3_arch := (hdr.metadata['exl3_arch'] or { '' }).trim_space().to_lower()
	if exl3_arch != 'flux1' {
		return false
	}
	mut has_fp8 := false
	mut has_scale := false
	for k, info in hdr.tensors {
		dt := info.dtype.trim_space().to_upper()
		if dt == 'F8_E4M3' || dt == 'FP8' || dt == 'FP8_E4M3' {
			has_fp8 = true
		}
		if k.ends_with('_scale') || k.ends_with('.scale_weight') || k.ends_with('.scale') {
			has_scale = true
		}
	}
	return has_fp8 && !has_scale
}

// detect_native_fp8_gemm_policy returns true when safetensors metadata opts into
// native FP8 E4M3 TensorCore GEMM dispatch (es_diff_linear_fp8_e4m3_bf16).
fn detect_native_fp8_gemm_policy(hdr &SafetensorsHeader) bool {
	if pol := hdr.metadata['use_native_fp8_gemm'] {
		if pol.trim_space().to_lower() == 'true' {
			return true
		}
	}
	if mode := hdr.metadata['fp8_gemm_mode'] {
		if mode.trim_space().to_lower() == 'native' {
			return true
		}
	}
	if qm := hdr.metadata['quant_mode'] {
		if qm.trim_space().to_lower() == 'fp8' {
			return true
		}
	}
	return false
}

// detect_svdquant_group_size returns the validated INT4 group size (positive
// multiple of 32) declared in safetensors metadata, or 0 when absent.
fn detect_svdquant_group_size(hdr &SafetensorsHeader) int {
	raw := (hdr.metadata['svdquant_group_size'] or { '' }).trim_space()
	if raw.len == 0 {
		return 0
	}
	gs := raw.int()
	if gs > 0 && (gs & 31) == 0 {
		return gs
	}
	return 0
}

fn svdquant_base_name(name string) string {
	if name.ends_with('.qweight') {
		return name.all_before_last('.qweight')
	}
	if name.ends_with('.weight') {
		return name.all_before_last('.weight')
	}
	return name
}

fn is_f32_dtype(dtype string) bool {
	dt := dtype.trim_space().to_upper()
	return dt == 'F32' || dt == 'FP32' || dt == 'FLOAT32'
}

fn is_bf16_dtype_exact(dtype string) bool {
	dt := dtype.trim_space().to_upper()
	return dt == 'BF16' || dt == 'BFLOAT16'
}

fn validate_svdquant_layer(layer &GpuSvdQuantLayer, k_dim int, n_dim int) ! {
	if layer.w_packed == unsafe { nil } || layer.w_scale == unsafe { nil } {
		return error('svdquant(${layer.name}): w_packed and w_scale must be non-nil')
	}
	if layer.in_features != k_dim || layer.out_features != n_dim {
		return error('svdquant(${layer.name}): dims (${layer.in_features}x${layer.out_features}) != (${k_dim}x${n_dim})')
	}
	if layer.group_size <= 0 || (layer.group_size & 31) != 0 || (k_dim % layer.group_size) != 0 {
		return error('svdquant(${layer.name}): invalid group_size=${layer.group_size} for k=${k_dim}')
	}
	if !layer.symmetric && layer.w_zero == unsafe { nil } {
		return error('svdquant(${layer.name}): asymmetric layer requires non-nil w_zero')
	}
	if layer.rank < 0 {
		return error('svdquant(${layer.name}): negative rank=${layer.rank}')
	}
	if layer.rank > 0 && (layer.l1_bf16 == unsafe { nil } || layer.l2_bf16 == unsafe { nil }) {
		return error('svdquant(${layer.name}): rank=${layer.rank} requires non-nil lowrank_a and lowrank_b')
	}
}

// resolve_svdquant_layer resolves an SVDQuant W4A4 layer from w.svdquant_layers
// or as a non-owning view over .qweight/.weight_scale/.weight_zero/.lowrank_a/.lowrank_b
// tensors already resident in w.dense_tensors.
fn resolve_svdquant_layer(ws &GpuModelWeights, d &GpuTensorBuf, k_dim int, n_dim int) !GpuSvdQuantLayer {
	if d.dev_ptr == unsafe { nil } {
		return error('svdquant(${d.name}): weight tensor dev_ptr is nil')
	}
	if k_dim <= 0 || n_dim <= 0 || (k_dim & 1) != 0 {
		return error('svdquant(${d.name}): invalid dims k=${k_dim} n=${n_dim} (k must be positive even)')
	}
	base := svdquant_base_name(d.name)
	if cached := ws.svdquant_layers[d.name] {
		validate_svdquant_layer(&cached, k_dim, n_dim)!
		return cached
	}
	if base != d.name {
		if cached := ws.svdquant_layers[base] {
			validate_svdquant_layer(&cached, k_dim, n_dim)!
			return cached
		}
	}
	w_packed_bytes := checked_mul_u64(u64(n_dim), u64(k_dim / 2))!
	if d.bytes < w_packed_bytes {
		return error('svdquant(${d.name}): qweight too small (${d.bytes} < ${w_packed_bytes})')
	}
	scale_cands := if base.len > 0 {
		['${base}.weight_scale', '${base}.w_scale', '${base}.qscales', '${d.name}_scale']
	} else {
		[]string{}
	}
	mut scale_buf := GpuTensorBuf{}
	mut found_scale := false
	for key in scale_cands {
		if sc := ws.dense_tensors[key] {
			scale_buf = sc
			found_scale = true
			break
		}
	}
	if !found_scale {
		return error('svdquant(${d.name}): missing required scale tensor (tried: ${scale_cands.join(', ')})')
	}
	if scale_buf.dev_ptr == unsafe { nil } || !is_f32_dtype(scale_buf.dtype) {
		return error('svdquant(${d.name}): scale tensor ${scale_buf.name} must be non-nil F32, got ${scale_buf.dtype}')
	}
	row_scale_bytes := checked_mul_u64(u64(n_dim), u64(sizeof(f32)))!
	if row_scale_bytes == 0 || scale_buf.bytes == 0 || (scale_buf.bytes % row_scale_bytes) != 0 {
		return error('svdquant(${d.name}): scale tensor ${scale_buf.name} bytes=${scale_buf.bytes} not divisible by n*4=${row_scale_bytes}')
	}
	num_groups_u64 := scale_buf.bytes / row_scale_bytes
	if num_groups_u64 == 0 || num_groups_u64 > u64(k_dim) || (u64(k_dim) % num_groups_u64) != 0 {
		return error('svdquant(${d.name}): invalid group count ${num_groups_u64} for k=${k_dim}')
	}
	group_size := int(u64(k_dim) / num_groups_u64)
	if group_size <= 0 || (group_size & 31) != 0 {
		return error('svdquant(${d.name}): derived group_size=${group_size} must be positive multiple of 32')
	}

	mut w_zero := unsafe { &f32(nil) }
	mut symmetric := true
	zero_cands := if base.len > 0 {
		['${base}.weight_zero', '${base}.w_zero', '${base}.qzeros']
	} else {
		[]string{}
	}
	for key in zero_cands {
		if zc := ws.dense_tensors[key] {
			if zc.dev_ptr == unsafe { nil } || !is_f32_dtype(zc.dtype) || zc.bytes != scale_buf.bytes {
				return error('svdquant(${d.name}): zero tensor ${key} must be non-nil F32 with bytes=${scale_buf.bytes}')
			}
			w_zero = unsafe { &f32(zc.dev_ptr) }
			symmetric = false
			break
		}
	}

	l1_cands := if base.len > 0 {
		['${base}.lowrank_a', '${base}.proj_down']
	} else {
		[]string{}
	}
	l2_cands := if base.len > 0 {
		['${base}.lowrank_b', '${base}.proj_up']
	} else {
		[]string{}
	}
	mut l1_buf := GpuTensorBuf{}
	mut found_l1 := false
	for key in l1_cands {
		if b := ws.dense_tensors[key] {
			l1_buf = b
			found_l1 = true
			break
		}
	}
	mut l2_buf := GpuTensorBuf{}
	mut found_l2 := false
	for key in l2_cands {
		if b := ws.dense_tensors[key] {
			l2_buf = b
			found_l2 = true
			break
		}
	}
	if found_l1 != found_l2 {
		return error('svdquant(${d.name}): lowrank_a and lowrank_b must both be present or both absent')
	}
	mut l1_ptr := voidptr(unsafe { nil })
	mut l2_ptr := voidptr(unsafe { nil })
	mut rank := 0
	if found_l1 {
		if l1_buf.dev_ptr == unsafe { nil } || l2_buf.dev_ptr == unsafe { nil } {
			return error('svdquant(${d.name}): lowrank pointers must be non-nil')
		}
		if !is_bf16_dtype_exact(l1_buf.dtype) || !is_bf16_dtype_exact(l2_buf.dtype) {
			return error('svdquant(${d.name}): lowrank tensors must be BF16, got ${l1_buf.dtype}/${l2_buf.dtype}')
		}
		l1_row_bytes := checked_mul_u64(u64(k_dim), u64(2))!
		if l1_buf.bytes == 0 || (l1_buf.bytes % l1_row_bytes) != 0 {
			return error('svdquant(${d.name}): lowrank_a bytes=${l1_buf.bytes} not divisible by k*2=${l1_row_bytes}')
		}
		rank_u64 := l1_buf.bytes / l1_row_bytes
		need_l2_bytes := checked_mul_u64(checked_mul_u64(rank_u64, u64(n_dim))!, u64(2))!
		if rank_u64 == 0 || l2_buf.bytes != need_l2_bytes {
			return error('svdquant(${d.name}): lowrank_b bytes=${l2_buf.bytes} != expected ${need_l2_bytes} for rank=${rank_u64}')
		}
		rank = int(rank_u64)
		l1_ptr = l1_buf.dev_ptr
		l2_ptr = l2_buf.dev_ptr
	}

	mut bias_ptr := voidptr(unsafe { nil })
	if base.len > 0 {
		if bb := ws.dense_tensors['${base}.bias'] {
			need_bias := checked_mul_u64(u64(n_dim), u64(2))!
			if bb.dev_ptr == unsafe { nil } || !is_bf16_dtype_exact(bb.dtype) || bb.bytes < need_bias {
				return error('svdquant(${d.name}): bias ${bb.name} must be non-nil BF16 >= ${need_bias} bytes')
			}
			bias_ptr = bb.dev_ptr
		}
	}

	layer := GpuSvdQuantLayer{
		name:         d.name
		w_packed:     unsafe { &u8(d.dev_ptr) }
		w_scale:      unsafe { &f32(scale_buf.dev_ptr) }
		w_zero:       w_zero
		l1_bf16:      l1_ptr
		l2_bf16:      l2_ptr
		bias_bf16:    bias_ptr
		in_features:  k_dim
		out_features: n_dim
		group_size:   group_size
		rank:         rank
		symmetric:    symmetric
		total_bytes:  d.bytes + scale_buf.bytes
		owns_buffers: false
	}
	validate_svdquant_layer(&layer, k_dim, n_dim)!
	return layer
}

// sync_stream_log synchronizes stream on cleanup/defer paths and emits a loud
// diagnostic if CUDA reports an error instead of silently swallowing it.
fn sync_stream_log(stream cuda.Stream, label string) {
	rc := cuda.stream_synchronize(stream)
	if rc != 0 {
		eprintln('[diffusion] stream_synchronize failed (${label}) rc=${rc}')
	}
}

// free_gpu_weights releases all EXL3 layer buffers, dense tensor buffers, FP8
// scale buffers, and the workspace allocation owned by w, synchronizing the
// associated stream first when present. Safe to call multiple times (idempotent).
pub fn free_gpu_weights(mut w GpuModelWeights) {
	if voidptr(w) == unsafe { nil } {
		return
	}
	if w.fp8_stream != unsafe { nil } {
		sync_stream_log(w.fp8_stream, 'free_gpu_weights')
	}
	for _, layer in w.exl3_layers {
		if layer.trellis != unsafe { nil } {
			cuda.free_device(layer.trellis)
		}
		if layer.suh != unsafe { nil } {
			cuda.free_device(layer.suh)
		}
		if layer.svh != unsafe { nil } {
			cuda.free_device(layer.svh)
		}
	}
	mut dense_ptrs := map[u64]bool{}
	if w.svdquant_layers.len > 0 {
		for _, buf in w.dense_tensors {
			if buf.dev_ptr != unsafe { nil } {
				dense_ptrs[u64(buf.dev_ptr)] = true
			}
		}
	}
	for _, layer in w.svdquant_layers {
		if layer.owns_buffers {
			if layer.w_packed != unsafe { nil } {
				cuda.free_device(voidptr(layer.w_packed))
			}
			if layer.w_scale != unsafe { nil } {
				cuda.free_device(voidptr(layer.w_scale))
			}
			if layer.w_zero != unsafe { nil } {
				cuda.free_device(voidptr(layer.w_zero))
			}
			for aux_ptr in [layer.l1_bf16, layer.l2_bf16, layer.bias_bf16] {
				if aux_ptr != unsafe { nil } && !dense_ptrs[u64(aux_ptr)] {
					dense_ptrs[u64(aux_ptr)] = true
					cuda.free_device(aux_ptr)
				}
			}
		}
	}
	for _, buf in w.dense_tensors {
		if buf.dev_ptr != unsafe { nil } {
			cuda.free_device(buf.dev_ptr)
		}
	}
	for _, buf in w.bf16_cache {
		if buf.dev_ptr != unsafe { nil } {
			cuda.free_device(buf.dev_ptr)
		}
	}
	for _, buf in w.fp8_row_scale_cache {
		if buf.dev_ptr != unsafe { nil } {
			cuda.free_device(buf.dev_ptr)
		}
	}
	for _, buf in w.pos_embed_cache {
		if buf.dev_ptr != unsafe { nil } {
			cuda.free_device(buf.dev_ptr)
		}
	}
	for _, buf in w.t5_rel_bias_cache {
		if buf.dev_ptr != unsafe { nil } {
			cuda.free_device(buf.dev_ptr)
		}
	}
	if w.fp8_scale_buf != unsafe { nil } {
		cuda.free_device(w.fp8_scale_buf)
		w.fp8_scale_buf = unsafe { nil }
	}
	if w.workspace_ptr != unsafe { nil } {
		cuda.free_device(w.workspace_ptr)
		w.workspace_ptr = unsafe { nil }
	}
	w.exl3_layers.clear()
	w.svdquant_layers.clear()
	w.dense_tensors.clear()
	w.bf16_cache.clear()
	w.fp8_row_scale_cache.clear()
	w.pos_embed_cache.clear()
	w.t5_rel_bias_cache.clear()
	w.total_vram_bytes = 0
	w.workspace_bytes = 0
	w.exl3_had_cache_bytes = 0
	w.fp8_scale_bytes = 0
	w.fp8_unit_cached = false
	w.fp8_stream = unsafe { nil }
	w.allow_unscaled_fp8 = false
	w.use_native_fp8_gemm = false
	w.svdquant_group_size = 0
}

// gpu_weights_get_or_cache_bf16_buf returns a device BF16 pointer for buf,
// converting FP8_E4M3/F16/F32 tensors once on device via native CUDA kernels
// and caching the converted buffer inside w.bf16_cache (freed by free_gpu_weights).
fn gpu_weights_get_or_cache_bf16_buf(mut w GpuModelWeights, buf &GpuTensorBuf, allow_unscaled_fp8 bool, expected_elems u64, label string, stream cuda.Stream) !voidptr {
	if buf.dev_ptr == unsafe { nil } {
		return error('gpu_weights: tensor ${buf.name} (${label}) has nil dev_ptr')
	}
	dt := buf.dtype.trim_space().to_upper()
	is_fp8 := dt == 'F8_E4M3' || dt == 'FP8' || dt == 'FP8_E4M3'
	if is_fp8 && !allow_unscaled_fp8 {
		return error('gpu_weights: unscaled FP8 tensor ${buf.name} (${label}) rejected without explicit allow_unscaled_fp8 policy')
	}
	elem_bytes := match dt {
		'F8_E4M3', 'FP8', 'FP8_E4M3' { u64(1) }
		'BF16', 'BFLOAT16', 'F16', 'FP16', 'FLOAT16' { u64(2) }
		'F32', 'FP32', 'FLOAT32' { u64(4) }
		else {
			return error('gpu_weights: unsupported dtype ${buf.dtype} for ${buf.name} (${label})')
		}
	}
	elems := if expected_elems > 0 { expected_elems } else { buf.bytes / elem_bytes }
	need := checked_mul_u64(elems, elem_bytes)!
	if buf.bytes < need {
		return error('gpu_weights: tensor ${buf.name} (${label}) too small (${buf.bytes} < ${need})')
	}
	if dt == 'BF16' || dt == 'BFLOAT16' {
		return buf.dev_ptr
	}
	out_bytes := checked_mul_u64(elems, u64(2))!
	cache_key := if buf.name.len > 0 { buf.name } else { label }
	mut old_cached_ptr := voidptr(unsafe { nil })
	mut old_cached_bytes := u64(0)
	if cached := w.bf16_cache[cache_key] {
		if cached.dev_ptr != unsafe { nil } && cached.bytes >= out_bytes {
			return cached.dev_ptr
		}
		if cached.dev_ptr != unsafe { nil } {
			old_cached_ptr = cached.dev_ptr
			old_cached_bytes = cached.bytes
		}
	}
	d_bf16 := cuda.malloc_device(out_bytes)!
	if is_fp8 {
		rc := cuda.diff_fp8_e4m3_to_bf16(unsafe { &u8(buf.dev_ptr) }, d_bf16, i64(elems), stream)
		if rc != 0 {
			cuda.free_device(d_bf16)
			return error('gpu_weights: FP8->BF16 cast failed for ${buf.name} (${label}) rc=${rc}')
		}
	} else if dt == 'F16' || dt == 'FP16' || dt == 'FLOAT16' {
		rc := cuda.diff_cast_bf16_f16(buf.dev_ptr, d_bf16, i64(elems), 1, stream)
		if rc != 0 {
			cuda.free_device(d_bf16)
			return error('gpu_weights: F16->BF16 cast failed for ${buf.name} (${label}) rc=${rc}')
		}
	} else {
		rc := cuda.diff_cast_bf16_f32(buf.dev_ptr, d_bf16, i64(elems), 1, stream)
		if rc != 0 {
			cuda.free_device(d_bf16)
			return error('gpu_weights: F32->BF16 cast failed for ${buf.name} (${label}) rc=${rc}')
		}
	}
	if w.fp8_stream == unsafe { nil } && stream != unsafe { nil } {
		w.fp8_stream = stream
	}
	new_buf := GpuTensorBuf{
		name:    cache_key
		dev_ptr: d_bf16
		bytes:   out_bytes
		dtype:   'BF16'
		shape:   buf.shape.clone()
	}
	if old_cached_ptr != unsafe { nil } {
		sync_stream_log(stream, 'gpu_weights.bf16_cache.grow')
		if w.fp8_stream != unsafe { nil } && w.fp8_stream != stream {
			sync_stream_log(w.fp8_stream, 'gpu_weights.bf16_cache.grow.fp8')
		}
		cuda.free_device(old_cached_ptr)
		w.bf16_cache.delete(cache_key)
		if w.total_vram_bytes >= old_cached_bytes {
			w.total_vram_bytes -= old_cached_bytes
		}
	}
	// Replace owned dense FP8/F16/F32 tensors in place after conversion to avoid 2x-3x VRAM retention.
	if orig := w.dense_tensors[cache_key] {
		orig_elems := orig.bytes / elem_bytes
		mut is_aliased := false
		if orig.dev_ptr == buf.dev_ptr && orig.dev_ptr != unsafe { nil } && orig.bytes == buf.bytes
			&& !is_bf16_dtype(orig.dtype) && orig.bytes % elem_bytes == 0
			&& (expected_elems == 0 || expected_elems >= orig_elems) {
			for k, other in w.dense_tensors {
				if k != cache_key && other.dev_ptr == orig.dev_ptr {
					is_aliased = true
					break
				}
			}
			if !is_aliased {
				sync_stream_log(stream, 'gpu_weights.dense_promote_bf16')
				if w.fp8_stream != unsafe { nil } && w.fp8_stream != stream {
					sync_stream_log(w.fp8_stream, 'gpu_weights.dense_promote_bf16.fp8')
				}
				cuda.free_device(orig.dev_ptr)
				if w.total_vram_bytes >= orig.bytes {
					w.total_vram_bytes -= orig.bytes
				}
				w.dense_tensors[cache_key] = new_buf
				w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, out_bytes) or {
					w.total_vram_bytes
				}
				return d_bf16
			}
		}
	}
	w.bf16_cache[cache_key] = new_buf
	w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, out_bytes) or { w.total_vram_bytes }
	return d_bf16
}

// gpu_weights_get_or_cache_bf16 looks up key in w.dense_tensors and returns a cached
// BF16 device pointer (casting FP8/F16/F32 once on device when needed).
fn gpu_weights_get_or_cache_bf16(mut w GpuModelWeights, key string, allow_unscaled_fp8 bool, expected_elems u64, label string, stream cuda.Stream) !voidptr {
	buf := w.dense_tensors[key] or {
		return error('gpu_weights: missing required tensor ${key}')
	}
	return gpu_weights_get_or_cache_bf16_buf(mut w, &buf, allow_unscaled_fp8, expected_elems,
		label, stream)
}

// ensure_gpu_workspace_on_stream ensures w owns a reusable device workspace of
// at least min_bytes. Allocates the replacement before freeing the previous
// buffer and synchronizes w.fp8_stream (or default stream when unset) and
// stream if distinct so in-flight kernels never observe a freed pointer.
fn ensure_gpu_workspace_on_stream(mut w GpuModelWeights, min_bytes u64, stream cuda.Stream) !voidptr {
	if min_bytes == 0 {
		return w.workspace_ptr
	}
	if w.workspace_ptr != unsafe { nil } && min_bytes <= w.workspace_bytes {
		if w.fp8_stream == unsafe { nil } && stream != unsafe { nil } {
			w.fp8_stream = stream
		}
		return w.workspace_ptr
	}
	new_ptr := cuda.malloc_device(min_bytes)!
	old_ptr := w.workspace_ptr
	old_bytes := w.workspace_bytes
	if old_ptr != unsafe { nil } {
		sync_target := if w.fp8_stream != unsafe { nil } {
			w.fp8_stream
		} else {
			cuda.Stream(unsafe { nil })
		}
		rc := cuda.stream_synchronize(sync_target)
		if rc != 0 {
			cuda.free_device(new_ptr)
			return error('ensure_gpu_workspace: stream sync failed before free rc=${rc}')
		}
		if stream != sync_target {
			rc2 := cuda.stream_synchronize(stream)
			if rc2 != 0 {
				cuda.free_device(new_ptr)
				return error('ensure_gpu_workspace: caller stream sync failed before free rc=${rc2}')
			}
		}
		cuda.free_device(old_ptr)
		if w.total_vram_bytes >= old_bytes {
			w.total_vram_bytes -= old_bytes
		} else {
			w.total_vram_bytes = 0
		}
	}
	w.workspace_ptr = new_ptr
	w.workspace_bytes = min_bytes
	w.total_vram_bytes += min_bytes
	if w.fp8_stream == unsafe { nil } && stream != unsafe { nil } {
		w.fp8_stream = stream
	}
	return new_ptr
}

// ensure_gpu_workspace ensures w owns a reusable device workspace of at least
// min_bytes. Allocates the replacement before freeing the previous buffer and
// synchronizes w.fp8_stream (or default stream when unset) so in-flight kernels
// never observe a freed pointer.
pub fn ensure_gpu_workspace(mut w GpuModelWeights, min_bytes u64) !voidptr {
	return ensure_gpu_workspace_on_stream(mut w, min_bytes, w.fp8_stream)
}

// load_gpu_exl3_manifest_weights loads a per-layer quantization.json EXL3
// diffusion checkpoint (each layer shard's trellis/suh/svh plus optional bias,
// unquantized.safetensors, and any external retained shards) using a bounded
// 4 MiB host staging buffer. Rolls back all device allocations on any error.
// Full-file SHA256 pre-reads are skipped here to avoid buffering multi-GB shards
// in host RAM; safetensors headers, tensor byte counts, and EOF bounds are
// verified strictly during streaming upload.
pub fn load_gpu_exl3_manifest_weights(model_dir string, arch DiffusionArch, stream cuda.Stream) !GpuModelWeights {
	manifest, descs := load_exl3_diffusion_descriptors(model_dir, false)!
	mut w := GpuModelWeights{
		arch:       arch
		fp8_stream: stream
	}
	mut extra_ptrs := []voidptr{}
	mut stage := []u8{len: int(gpu_weights_chunk_bytes)}
	mut max_bf16 := u64(0)

	for desc in descs {
		hdr := read_safetensors_header(desc.trellis_shard) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		t_key := resolve_manifest_tensor_key(&hdr, desc.trellis_key, 'trellis') or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		suh_key := resolve_manifest_tensor_key(&hdr, desc.suh_key, 'suh') or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		svh_key := resolve_manifest_tensor_key(&hdr, desc.svh_key, 'svh') or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		mut f := os.open(desc.trellis_shard) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		t_buf := stream_tensor_to_gpu(mut f, &hdr, t_key, mut stage, stream) or {
			f.close()
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		extra_ptrs << t_buf.dev_ptr
		suh_buf := stream_tensor_to_gpu(mut f, &hdr, suh_key, mut stage, stream) or {
			f.close()
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		extra_ptrs << suh_buf.dev_ptr
		svh_buf := stream_tensor_to_gpu(mut f, &hdr, svh_key, mut stage, stream) or {
			f.close()
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		extra_ptrs << svh_buf.dev_ptr
		exl3_validate_uploaded_suh_svh(desc.name, suh_buf.dtype, suh_buf.bytes, desc.in_features,
			svh_buf.dtype, svh_buf.bytes, desc.out_features) or {
			f.close()
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		cb_id := if desc.mul1 && '${desc.name}.mul1' in hdr.tensors {
			exl3_read_mul1_codebook_id(desc.trellis_shard, &hdr, desc.name, desc.mcg) or {
				f.close()
				rollback_gpu_load(mut w, mut extra_ptrs)
				return err
			}
		} else {
			desc.codebook_id
		}

		// Optional inline bias tensor stored inside the layer shard.
		bias_key_pref := '${desc.name}.bias'
		mut bias_src_key := ''
		if bias_key_pref in hdr.tensors {
			bias_src_key = bias_key_pref
		} else if 'bias' in hdr.tensors {
			bias_src_key = 'bias'
		}
		if bias_src_key.len > 0 {
			b_buf := stream_tensor_to_gpu(mut f, &hdr, bias_src_key, mut stage, stream) or {
				f.close()
				rollback_gpu_load(mut w, mut extra_ptrs)
				return err
			}
			extra_ptrs << b_buf.dev_ptr
			if is_bf16_dtype(b_buf.dtype) && b_buf.bytes > max_bf16 {
				max_bf16 = b_buf.bytes
			}
			w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, b_buf.bytes) or {
				f.close()
				rollback_gpu_load(mut w, mut extra_ptrs)
				return err
			}
			w.dense_tensors[bias_key_pref] = GpuTensorBuf{
				name:    bias_key_pref
				dev_ptr: b_buf.dev_ptr
				bytes:   b_buf.bytes
				dtype:   b_buf.dtype
				shape:   b_buf.shape
			}
			extra_ptrs.pop()
		}
		f.close()

		layer_bytes := checked_add_u64(checked_add_u64(t_buf.bytes, suh_buf.bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}, svh_buf.bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, layer_bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		w.exl3_layers[desc.name] = GpuExl3Layer{
			name:         desc.name
			trellis:      t_buf.dev_ptr
			suh:          suh_buf.dev_ptr
			svh:          svh_buf.dev_ptr
			in_features:  desc.in_features
			out_features: desc.out_features
			bits:         desc.bits_per_weight
			codebook_id:  cb_id
			total_bytes:  layer_bytes
		}
		extra_ptrs.clear()
	}

	if manifest.unquantized_file.len > 0 {
		unq_path := os.join_path(model_dir, manifest.unquantized_file)
		if os.is_file(unq_path) {
			unq_hdr := read_safetensors_header(unq_path) or {
				rollback_gpu_load(mut w, mut extra_ptrs)
				return err
			}
			mut unq_keys := unq_hdr.tensors.keys()
			unq_keys.sort()
			max_bf16 = upload_dense_file_to_gpu(unq_path, &unq_hdr, unq_keys, mut w, mut stage,
				max_bf16, stream) or {
				rollback_gpu_load(mut w, mut extra_ptrs)
				return err
			}
		} else if manifest.unquantized_sha256.len > 0 {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return error('missing unquantized file referenced by manifest: ${unq_path}')
		}
	}

	for ret in manifest.retained {
		if ret.name in w.dense_tensors {
			continue
		}
		ret_path := os.join_path(model_dir, ret.file)
		if !os.is_file(ret_path) {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return error('missing retained tensor file for ${ret.name}: ${ret_path}')
		}
		ret_hdr := read_safetensors_header(ret_path) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		max_bf16 = upload_dense_file_to_gpu(ret_path, &ret_hdr, [ret.name], mut w, mut stage,
			max_bf16, stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
	}

	ws_bytes := compute_exl3_workspace_bytes(descs, max_bf16, gpu_weights_default_workspace_rows) or {
		rollback_gpu_load(mut w, mut extra_ptrs)
		return err
	}
	if ws_bytes > 0 {
		ensure_gpu_workspace(mut w, ws_bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
	}
	return w
}

struct PartialExl3Upload {
mut:
	trellis       voidptr
	suh           voidptr
	svh           voidptr
	trellis_bytes u64
	suh_dtype     string
	suh_bytes     u64
	svh_dtype     string
	svh_bytes     u64
}

fn exl3_validate_uploaded_suh_svh(name string, suh_dtype string, suh_bytes u64, in_feat int, svh_dtype string, svh_bytes u64, out_feat int) ! {
	if !exl3_is_f16_dtype(suh_dtype) {
		return error('gpu_weights: EXL3 ${name}.suh must have dtype F16, got ${suh_dtype}')
	}
	if !exl3_is_f16_dtype(svh_dtype) {
		return error('gpu_weights: EXL3 ${name}.svh must have dtype F16, got ${svh_dtype}')
	}
	need_suh := u64(in_feat) * 2
	if suh_bytes != need_suh {
		return error('gpu_weights: EXL3 ${name}.suh byte length ${suh_bytes} != expected ${need_suh}')
	}
	need_svh := u64(out_feat) * 2
	if svh_bytes != need_svh {
		return error('gpu_weights: EXL3 ${name}.svh byte length ${svh_bytes} != expected ${need_svh}')
	}
	if (in_feat & 127) != 0 {
		return error('gpu_weights: EXL3 ${name} has non-128-aligned in_features=${in_feat} with suh Hadamard rotation (must be multiple of 128 or stored dense)')
	}
	if (out_feat & 127) != 0 {
		return error('gpu_weights: EXL3 ${name} has non-128-aligned out_features=${out_feat} with svh Hadamard rotation (must be multiple of 128 or stored dense)')
	}
}

fn free_partial_exl3_map(mut partial map[string]PartialExl3Upload) {
	for _, p in partial {
		if p.trellis != unsafe { nil } {
			cuda.free_device(p.trellis)
		}
		if p.suh != unsafe { nil } {
			cuda.free_device(p.suh)
		}
		if p.svh != unsafe { nil } {
			cuda.free_device(p.svh)
		}
	}
	partial.clear()
}

struct ShardTensorTask {
	layer_name string
	tensor_key string
	slot       u8 // 0=dense, 1=trellis, 2=suh, 3=svh
}

fn is_unused_diffusion_te_layer(name string) bool {
	return name == 'lm_head' || name.starts_with('lm_head.')
}

// load_gpu_sharded_exl3_weights loads a sharded EXL3 safetensors directory
// (trellis/suh/svh triplets plus retained norms/embeddings/biases) using a
// bounded 4 MiB host staging buffer and rolls back all GPU allocations on error.
// Unused generative LM head layers (`lm_head` / `lm_head.*`) are skipped so
// diffusion text encoders do not allocate unneeded weights or workspace VRAM.
pub fn load_gpu_sharded_exl3_weights(dir string, arch DiffusionArch, stream cuda.Stream) !GpuModelWeights {
	layout := discover_exl3_sharded_layers(dir)!
	mut active_layers := []Exl3LinearDesc{cap: layout.layers.len}
	for desc in layout.layers {
		if is_unused_diffusion_te_layer(desc.name) {
			continue
		}
		active_layers << desc
	}
	mut w := GpuModelWeights{
		arch:       arch
		fp8_stream: stream
	}
	mut partial := map[string]PartialExl3Upload{}
	mut tasks_by_shard := map[string][]ShardTensorTask{}

	for desc in active_layers {
		partial[desc.name] = PartialExl3Upload{}
		tasks_by_shard[desc.trellis_shard] << ShardTensorTask{
			layer_name: desc.name
			tensor_key: desc.trellis_key
			slot:       1
		}
		tasks_by_shard[desc.suh_shard] << ShardTensorTask{
			layer_name: desc.name
			tensor_key: desc.suh_key
			slot:       2
		}
		tasks_by_shard[desc.svh_shard] << ShardTensorTask{
			layer_name: desc.name
			tensor_key: desc.svh_key
			slot:       3
		}
	}

	// Map retained tensor names to their owning shard path.
	shards, _ := collect_safetensors_shards(dir)!
	mut hdr_cache := map[string]SafetensorsHeader{}
	mut retained_set := map[string]bool{}
	for rk in layout.retained_tensors {
		if is_unused_diffusion_te_layer(rk) {
			continue
		}
		retained_set[rk] = true
	}
	for shard_path in shards {
		hdr := read_safetensors_header(shard_path)!
		hdr_cache[shard_path] = hdr
		for tname, _ in hdr.tensors {
			if tname in retained_set {
				tasks_by_shard[shard_path] << ShardTensorTask{
					layer_name: ''
					tensor_key: tname
					slot:       0
				}
			}
		}
	}

	mut shard_keys := tasks_by_shard.keys()
	shard_keys.sort()
	mut stage := []u8{len: int(gpu_weights_chunk_bytes)}
	mut max_bf16 := u64(0)

	for shard_path in shard_keys {
		hdr := hdr_cache[shard_path] or {
			free_partial_exl3_map(mut partial)
			free_gpu_weights(mut w)
			return error('missing cached header for shard: ${shard_path}')
		}
		mut f := os.open(shard_path) or {
			free_partial_exl3_map(mut partial)
			free_gpu_weights(mut w)
			return err
		}
		tasks := tasks_by_shard[shard_path] or { []ShardTensorTask{} }
		for task in tasks {
			buf := stream_tensor_to_gpu(mut f, &hdr, task.tensor_key, mut stage, stream) or {
				f.close()
				free_partial_exl3_map(mut partial)
				free_gpu_weights(mut w)
				return err
			}
			if task.slot == 0 {
				if is_bf16_dtype(buf.dtype) && buf.bytes > max_bf16 {
					max_bf16 = buf.bytes
				}
				w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, buf.bytes) or {
					cuda.free_device(buf.dev_ptr)
					f.close()
					free_partial_exl3_map(mut partial)
					free_gpu_weights(mut w)
					return err
				}
				if _ := w.dense_tensors[task.tensor_key] {
					cuda.free_device(buf.dev_ptr)
					f.close()
					free_partial_exl3_map(mut partial)
					free_gpu_weights(mut w)
					return error('gpu_weights: duplicate dense tensor key ${task.tensor_key}')
				}
				w.dense_tensors[task.tensor_key] = buf
			} else {
				mut p := partial[task.layer_name] or { PartialExl3Upload{} }
				match task.slot {
					1 {
						if p.trellis != unsafe { nil } {
							cuda.free_device(buf.dev_ptr)
							f.close()
							free_partial_exl3_map(mut partial)
							free_gpu_weights(mut w)
							return error('gpu_weights: duplicate EXL3 trellis slot for ${task.layer_name}')
						}
						p.trellis = buf.dev_ptr
						p.trellis_bytes = buf.bytes
					}
					2 {
						if p.suh != unsafe { nil } {
							cuda.free_device(buf.dev_ptr)
							f.close()
							free_partial_exl3_map(mut partial)
							free_gpu_weights(mut w)
							return error('gpu_weights: duplicate EXL3 suh slot for ${task.layer_name}')
						}
						p.suh = buf.dev_ptr
						p.suh_dtype = buf.dtype
						p.suh_bytes = buf.bytes
					}
					else {
						if p.svh != unsafe { nil } {
							cuda.free_device(buf.dev_ptr)
							f.close()
							free_partial_exl3_map(mut partial)
							free_gpu_weights(mut w)
							return error('gpu_weights: duplicate EXL3 svh slot for ${task.layer_name}')
						}
						p.svh = buf.dev_ptr
						p.svh_dtype = buf.dtype
						p.svh_bytes = buf.bytes
					}
				}
				partial[task.layer_name] = p
			}
		}
		f.close()
	}

	for desc in active_layers {
		p := partial[desc.name] or {
			free_partial_exl3_map(mut partial)
			free_gpu_weights(mut w)
			return error('missing uploaded EXL3 components for ${desc.name}')
		}
		if p.trellis == unsafe { nil } || p.suh == unsafe { nil } || p.svh == unsafe { nil } {
			free_partial_exl3_map(mut partial)
			free_gpu_weights(mut w)
			return error('incomplete EXL3 upload for ${desc.name}')
		}
		exl3_validate_uploaded_suh_svh(desc.name, p.suh_dtype, p.suh_bytes, desc.in_features,
			p.svh_dtype, p.svh_bytes, desc.out_features) or {
			free_partial_exl3_map(mut partial)
			free_gpu_weights(mut w)
			return err
		}
		layer_bytes := checked_add_u64(checked_add_u64(p.trellis_bytes, p.suh_bytes) or {
			free_partial_exl3_map(mut partial)
			free_gpu_weights(mut w)
			return err
		}, p.svh_bytes) or {
			free_partial_exl3_map(mut partial)
			free_gpu_weights(mut w)
			return err
		}
		w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, layer_bytes) or {
			free_partial_exl3_map(mut partial)
			free_gpu_weights(mut w)
			return err
		}
		w.exl3_layers[desc.name] = GpuExl3Layer{
			name:         desc.name
			trellis:      p.trellis
			suh:          p.suh
			svh:          p.svh
			in_features:  desc.in_features
			out_features: desc.out_features
			bits:         desc.bits_per_weight
			codebook_id:  desc.codebook_id
			total_bytes:  layer_bytes
		}
		partial.delete(desc.name)
	}
	free_partial_exl3_map(mut partial)

	ws_bytes := compute_exl3_workspace_bytes(active_layers, max_bf16,
		gpu_weights_default_workspace_rows) or {
		free_gpu_weights(mut w)
		return err
	}
	if ws_bytes > 0 {
		ensure_gpu_workspace(mut w, ws_bytes) or {
			free_gpu_weights(mut w)
			return err
		}
	}
	return w
}

fn upload_singlefile_exl3_layer(mut f os.File, hdr &SafetensorsHeader, desc &Exl3LinearDesc, mut w GpuModelWeights, mut extra_ptrs []voidptr, mut stage []u8, stream cuda.Stream) ! {
	t_buf := stream_tensor_to_gpu(mut f, hdr, desc.trellis_key, mut stage, stream)!
	extra_ptrs << t_buf.dev_ptr
	suh_buf := stream_tensor_to_gpu(mut f, hdr, desc.suh_key, mut stage, stream)!
	extra_ptrs << suh_buf.dev_ptr
	svh_buf := stream_tensor_to_gpu(mut f, hdr, desc.svh_key, mut stage, stream)!
	extra_ptrs << svh_buf.dev_ptr
	exl3_validate_uploaded_suh_svh(desc.name, suh_buf.dtype, suh_buf.bytes, desc.in_features,
		svh_buf.dtype, svh_buf.bytes, desc.out_features)!
	layer_bytes := checked_add_u64(checked_add_u64(t_buf.bytes, suh_buf.bytes)!, svh_buf.bytes)!
	w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, layer_bytes)!
	w.exl3_layers[desc.name] = GpuExl3Layer{
		name:         desc.name
		trellis:      t_buf.dev_ptr
		suh:          suh_buf.dev_ptr
		svh:          svh_buf.dev_ptr
		in_features:  desc.in_features
		out_features: desc.out_features
		bits:         desc.bits_per_weight
		codebook_id:  desc.codebook_id
		total_bytes:  layer_bytes
	}
	extra_ptrs.clear()
}

// load_gpu_singlefile_weights loads a single-file .safetensors checkpoint
// (dense or single-file EXL3) using partition_single_file_safetensors and a
// bounded 4 MiB host staging buffer. Rolls back all device allocations on error.
pub fn load_gpu_singlefile_weights(path string, stream cuda.Stream) !GpuModelWeights {
	part := partition_single_file_safetensors(path)!
	hdr := read_safetensors_header(path)!
	mut w := GpuModelWeights{
		arch:                part.arch
		fp8_stream:          stream
		allow_unscaled_fp8:  detect_unscaled_fp8_policy(&hdr)
		use_native_fp8_gemm: detect_native_fp8_gemm_policy(&hdr)
		svdquant_group_size: detect_svdquant_group_size(&hdr)
	}
	mut extra_ptrs := []voidptr{}
	mut stage := []u8{len: int(gpu_weights_chunk_bytes)}
	mut max_bf16 := u64(0)
	mut all_exl3_descs := []Exl3LinearDesc{cap: part.backbone_exl3.len + part.text_encoder_exl3.len}

	mut f := os.open(path)!
	defer {
		f.close()
	}

	for desc in part.backbone_exl3 {
		upload_singlefile_exl3_layer(mut f, &hdr, &desc, mut w, mut extra_ptrs, mut stage,
			stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		all_exl3_descs << desc
	}
	for desc in part.text_encoder_exl3 {
		upload_singlefile_exl3_layer(mut f, &hdr, &desc, mut w, mut extra_ptrs, mut stage,
			stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		all_exl3_descs << desc
	}

	mut dense_keys := []string{cap: part.backbone_dense.len + part.text_encoder_dense.len +
		part.vae_keys.len + part.other_keys.len}
	for k in part.backbone_dense {
		dense_keys << k
	}
	for k in part.text_encoder_dense {
		dense_keys << k
	}
	for k in part.vae_keys {
		dense_keys << k
	}
	for k in part.other_keys {
		if k in hdr.tensors {
			dense_keys << k
		} else if '${k}.trellis' in hdr.tensors {
			desc := build_single_file_exl3_desc(&hdr, k) or {
				rollback_gpu_load(mut w, mut extra_ptrs)
				return err
			}
			upload_singlefile_exl3_layer(mut f, &hdr, &desc, mut w, mut extra_ptrs, mut stage,
				stream) or {
				rollback_gpu_load(mut w, mut extra_ptrs)
				return err
			}
			all_exl3_descs << desc
		}
	}

	for k in dense_keys {
		buf := stream_tensor_to_gpu(mut f, &hdr, k, mut stage, stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		if is_bf16_dtype(buf.dtype) && buf.bytes > max_bf16 {
			max_bf16 = buf.bytes
		}
		w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, buf.bytes) or {
			cuda.free_device(buf.dev_ptr)
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		if _ := w.dense_tensors[k] {
			cuda.free_device(buf.dev_ptr)
			rollback_gpu_load(mut w, mut extra_ptrs)
			return error('gpu_weights: duplicate dense tensor key ${k}')
		}
		w.dense_tensors[k] = buf
	}

	ws_bytes := compute_exl3_workspace_bytes(all_exl3_descs, max_bf16,
		gpu_weights_default_workspace_rows) or {
		rollback_gpu_load(mut w, mut extra_ptrs)
		return err
	}
	if ws_bytes > 0 {
		ensure_gpu_workspace(mut w, ws_bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
	}
	return w
}

// load_gpu_safetensors_subset loads all tensors from path whose names start with
// prefix_filter (empty loads all tensors) into dense_tensors using a bounded
// 4 MiB host staging buffer. Rolls back all device allocations on error.
pub fn load_gpu_safetensors_subset(path string, prefix_filter string, stream cuda.Stream) !GpuModelWeights {
	hdr := read_safetensors_header(path)!
	mut keys := []string{}
	for k, _ in hdr.tensors {
		if prefix_filter.len == 0 || k.starts_with(prefix_filter) {
			keys << k
		}
	}
	keys.sort()

	mut w := GpuModelWeights{
		fp8_stream: stream
	}
	mut stage := []u8{len: int(gpu_weights_chunk_bytes)}
	mut max_bf16 := u64(0)
	if keys.len > 0 {
		max_bf16 = upload_dense_file_to_gpu(path, &hdr, keys, mut w, mut stage, max_bf16,
			stream) or {
			free_gpu_weights(mut w)
			return err
		}
	}
	cast_bytes := compute_bounded_cast_bytes(max_bf16)
	if cast_bytes > 0 {
		ensure_gpu_workspace(mut w, cast_bytes) or {
			free_gpu_weights(mut w)
			return err
		}
	}
	return w
}
