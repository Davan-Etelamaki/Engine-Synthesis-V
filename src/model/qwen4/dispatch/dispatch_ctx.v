// DispatchCtx provides narrow pointer/dim/flag inputs for stateless kernel
// dispatch functions in model.qwen4.dispatch without importing Qwen4ExpModel.
module dispatch

import config
import cuda
import model.qwen4.infra

@[heap]
pub struct FoldedLoraState {
pub mut:
	w_folded     voidptr
	workspace    &f32 = unsafe { nil }
	done_counter &i32 = unsafe { nil }
	epoch        i32
}

pub struct DispatchCtx {
pub mut:
	cfg             config.RuntimeConfig
	dims            infra.ModelDims
	streams         cuda.StreamPair
	act             infra.ActivationScratch
	kv_bufs         infra.KvRuntimeBuffers
	gdn_bufs        infra.GdnRuntimeBuffers
	act_region_size u64
	capture_locked  bool
	dry_run         bool
	fused_lora      &FoldedLoraState = unsafe { nil }
	is_dense_arch   bool
	streams_row_cap int
	layer0          infra.LayerRuntimeWeights
	has_layer0      bool
	invalidate_cb   fn () = unsafe { nil }
}
