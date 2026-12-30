module gpu_weights

import cuda
import diffusion.core

struct ChunkSpan {
	file_offset u64
	dst_offset  u64
	length      u64
}

pub fn gpu_dtype_byte_size(dtype string) !u64 {
	return match dtype {
		'F32', 'I32', 'U32' { u64(4) }
		'F16', 'BF16', 'I16', 'U16' { u64(2) }
		'F64', 'I64', 'U64' { u64(8) }
		'U8', 'I8', 'BOOL', 'F8_E4M3', 'F8_E5M2', 'FP8' { u64(1) }
		else { error('unsupported safetensors dtype for GPU upload: ${dtype}') }
	}
}

fn validate_safetensors_tensor_bytes(info &core.SafetensorsTensorInfo) !u64 {
	elem_bytes := gpu_dtype_byte_size(info.dtype)!
	mut elem_count := u64(1)
	for d in info.shape {
		if d < 0 {
			return error('negative tensor dimension ${d} for ${info.name}')
		}
		elem_count = core.checked_mul_u64(elem_count, u64(d))!
	}
	expected := core.checked_mul_u64(elem_count, elem_bytes)!
	if info.length != expected {
		return error('tensor ${info.name} byte size mismatch: header=${info.length} expected=${expected}')
	}
	return info.length
}

fn compute_chunk_spans(base_file_offset u64, total_bytes u64, chunk_bytes u64) ![]ChunkSpan {
	if chunk_bytes == 0 {
		return error('chunk_bytes must be > 0')
	}
	_ = core.checked_add_u64(base_file_offset, total_bytes)!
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

pub fn compute_bounded_cast_bytes(max_bf16_bytes u64) u64 {
	if max_bf16_bytes > gpu_weights_max_cast_bytes {
		return gpu_weights_max_cast_bytes
	}
	return max_bf16_bytes
}

pub fn compute_exl3_workspace_bytes(descs []core.Exl3LinearDesc, max_bf16_bytes u64, rows int) !u64 {
	if rows <= 0 {
		return error('workspace rows must be > 0, got ${rows}')
	}
	mut max_scratch := u64(0)
	for d in descs {
		if d.in_features <= 0 || d.out_features <= 0 {
			continue
		}
		work_x := core.checked_mul_u64(core.checked_mul_u64(u64(rows), u64(d.in_features))!, u64(2))!
		w_f16 := core.checked_mul_u64(core.checked_mul_u64(u64(d.in_features), u64(d.out_features))!,
			u64(2))!
		s := core.checked_add_u64(work_x, w_f16)!
		if s > max_scratch {
			max_scratch = s
		}
	}
	cast_bytes := compute_bounded_cast_bytes(max_bf16_bytes)
	return core.checked_add_u64(max_scratch, cast_bytes)
}

pub fn is_bf16_dtype(dtype string) bool {
	return dtype.to_upper() == 'BF16'
}

fn resolve_manifest_tensor_key(hdr &core.SafetensorsHeader, preferred string, fallback string) !string {
	if preferred in hdr.tensors {
		return preferred
	}
	if fallback in hdr.tensors {
		return fallback
	}
	return error('missing EXL3 tensor key (${preferred} or ${fallback}) in ${hdr.path}')
}

// detect_unscaled_fp8_policy returns true only when a safetensors header
// explicitly declares unscaled FP8 weights via metadata or matches the verified
// RealFlux EXL3 flux1 format (F8_E4M3 non-trellis weights with zero scale tensors).
pub fn detect_unscaled_fp8_policy(hdr &core.SafetensorsHeader) bool {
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
pub fn detect_native_fp8_gemm_policy(hdr &core.SafetensorsHeader) bool {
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
pub fn detect_svdquant_group_size(hdr &core.SafetensorsHeader) int {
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
	w_packed_bytes := core.checked_mul_u64(u64(n_dim), u64(k_dim / 2))!
	if d.bytes < w_packed_bytes {
		return error('svdquant(${d.name}): qweight too small (${d.bytes} < ${w_packed_bytes})')
	}
	if base.len == 0 {
		return error('svdquant(${d.name}): empty base tensor name')
	}
	scale_cands := ['${base}.weight_scale', '${base}.w_scale', '${base}.qscales', '${d.name}_scale']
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
	row_scale_bytes := core.checked_mul_u64(u64(n_dim), u64(sizeof(f32)))!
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
	zero_cands := ['${base}.weight_zero', '${base}.w_zero', '${base}.qzeros']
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

	l1_cands := ['${base}.lowrank_a', '${base}.proj_down']
	l2_cands := ['${base}.lowrank_b', '${base}.proj_up']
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
		l1_row_bytes := core.checked_mul_u64(u64(k_dim), u64(2))!
		if l1_buf.bytes == 0 || (l1_buf.bytes % l1_row_bytes) != 0 {
			return error('svdquant(${d.name}): lowrank_a bytes=${l1_buf.bytes} not divisible by k*2=${l1_row_bytes}')
		}
		rank_u64 := l1_buf.bytes / l1_row_bytes
		need_l2_bytes := core.checked_mul_u64(core.checked_mul_u64(rank_u64, u64(n_dim))!, u64(2))!
		if rank_u64 == 0 || l2_buf.bytes != need_l2_bytes {
			return error('svdquant(${d.name}): lowrank_b bytes=${l2_buf.bytes} != expected ${need_l2_bytes} for rank=${rank_u64}')
		}
		rank = int(rank_u64)
		l1_ptr = l1_buf.dev_ptr
		l2_ptr = l2_buf.dev_ptr
	}

	mut bias_ptr := voidptr(unsafe { nil })
	if bb := ws.dense_tensors['${base}.bias'] {
		need_bias := core.checked_mul_u64(u64(n_dim), u64(2))!
		if bb.dev_ptr == unsafe { nil } || (!is_bf16_dtype_exact(bb.dtype) || bb.bytes < need_bias) {
			return error('svdquant(${d.name}): bias ${bb.name} must be non-nil BF16 >= ${need_bias} bytes')
		}
		bias_ptr = bb.dev_ptr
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

fn can_promote_dense_tensor_in_place(orig &GpuTensorBuf, buf &GpuTensorBuf, elem_bytes u64, elems u64) bool {
	return elem_bytes > 0 && orig.dev_ptr == buf.dev_ptr && orig.dev_ptr != unsafe { nil }
		&& orig.bytes == buf.bytes && !is_bf16_dtype(orig.dtype)
		&& orig.bytes % elem_bytes == 0 && elems == orig.bytes / elem_bytes
}

fn should_sync_other_stream(other cuda.Stream, active cuda.Stream) bool {
	return other != unsafe { nil } && other != active
}

fn exl3_validate_uploaded_suh_svh(name string, suh_dtype string, suh_bytes u64, in_feat int, svh_dtype string, svh_bytes u64, out_feat int) ! {
	if !core.exl3_is_f16_dtype(suh_dtype) {
		return error('gpu_weights: EXL3 ${name}.suh must have dtype F16, got ${suh_dtype}')
	}
	if !core.exl3_is_f16_dtype(svh_dtype) {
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

fn is_unused_diffusion_te_layer(name string) bool {
	return name == 'lm_head' || name.starts_with('lm_head.')
}
