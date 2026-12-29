module contracts

// Pure L0 vision tensor metadata, locator, and source port interface shared
// between multimodal and loader without creating a multimodal -> loader edge.
// Zero C/FFI declarations, #flag directives, or OS I/O.

pub const fitq_decoded_dtype = 'FITQ_DECODED'

pub struct VisionTensorMeta {
pub:
	name   string
	dtype  string
	shape  []i64
	offset u64
	length u64
}

pub struct VisionTensorLoc {
pub:
	shard_idx   int
	shard_path  string
	data_offset u64
	meta        VisionTensorMeta
}

pub struct VisionShardView {
pub:
	path        string
	data_offset u64
	tensors     map[string]VisionTensorMeta
}

pub enum VisionQuantFormat {
	fp16
	bf16
	fp32
	fp8_e4m3
	exl3
	nvfp4
	int8_w32
	mxfp4
}

pub struct VisionQuantTensorDesc {
pub:
	base_name        string
	fmt              VisionQuantFormat
	weight           VisionTensorLoc
	scales           ?VisionTensorLoc
	suh              ?VisionTensorLoc
	svh              ?VisionTensorLoc
	global_scale_loc ?VisionTensorLoc
	global_scale     f32 = 1.0
	bits_per_weight  int = 16
	codebook_id      int
	block_scale_rows int
	block_scale_cols int
}

pub interface VisionTensorSource {
	find_tensor(name string) ?VisionTensorLoc
	read_bytes(loc VisionTensorLoc) ![]u8
	is_fitq() bool
	shards_view() []VisionShardView
	resolve_quant_tensor(base_name string) ?VisionQuantTensorDesc
}

pub struct EmptyVisionTensorSource {}

pub fn (e EmptyVisionTensorSource) find_tensor(name string) ?VisionTensorLoc {
	_ = name
	return none
}

pub fn (e EmptyVisionTensorSource) read_bytes(loc VisionTensorLoc) ![]u8 {
	return error('vision tensor source not configured for ${loc.meta.name}')
}

pub fn (e EmptyVisionTensorSource) is_fitq() bool {
	return false
}

pub fn (e EmptyVisionTensorSource) shards_view() []VisionShardView {
	return []VisionShardView{}
}

pub fn (e EmptyVisionTensorSource) resolve_quant_tensor(base_name string) ?VisionQuantTensorDesc {
	_ = base_name
	return none
}

// is_native_bf16_vision_tensor returns true for Pixtral/NemoChonk vision tower
// tensors whose GPU kernels consume native BF16 weights directly without
// BF16->FP16 preload conversion.
pub fn is_native_bf16_vision_tensor(name string) bool {
	return name.starts_with('vision_encoder.')
		|| name.starts_with('patch_merger.')
		|| name.starts_with('vision_language_adapter.')
		|| name.starts_with('pre_mm_projector_norm.')
}
