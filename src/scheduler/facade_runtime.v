// Thin L4 scheduler runtime, DraftWindow, and CUDA-control facade re-exporting
// model.*, scheduler.infra, and cuda HAL controls with zero storage/server imports.
module scheduler

import config
import cuda
import json2
import model.adapters
import model.qwen4
import model.qwen4.infra as q4_infra
import model.qwen4.runtime as q4_rt
import scheduler.infra as sched_infra

pub type Qwen4ExpModel = qwen4.Qwen4ExpModel
pub type DraftWindowRuntime = sched_infra.DraftWindowRuntime
pub type DraftWindowSnapshot = sched_infra.DraftWindowSnapshot
pub type GdnDraftWindowPool = sched_infra.GdnDraftWindowPool
pub type CoLocatedKvLayout = sched_infra.CoLocatedKvLayout
pub type DraftWindowRingSlot = sched_infra.DraftWindowRingSlot
pub type TargetKvGroupSpec = sched_infra.TargetKvGroupSpec
pub type DraftKvAppendSpec = sched_infra.DraftKvAppendSpec
pub type FixedWindowContext = sched_infra.FixedWindowContext

pub const gpu_cuda_memcpy_device_to_host = cuda.cuda_memcpy_device_to_host
pub const draft_window_resident_slot_limit = sched_infra.draft_window_resident_slot_limit
pub const draft_window_host_budget_bytes = sched_infra.draft_window_host_budget_bytes

pub fn new_draft_window_runtime_with_cuda(mdl &qwen4.Qwen4ExpModel, cfg &config.RuntimeConfig, slot_cap int, cuda_enabled bool) !&DraftWindowRuntime {
	return sched_infra.new_draft_window_runtime_with_cuda(mdl, cfg, slot_cap, cuda_enabled)!
}

pub fn destroy_mtp_step_graph(mut head q4_infra.MtpHeadDesc) {
	q4_rt.destroy_mtp_step_graph(mut head)
}

pub fn parse_ephemeral_edits_any(raw json2.Any) []adapters.EphemeralUnitEdit {
	return adapters.parse_ephemeral_edits_any(raw)
}

pub fn gpu_get_deterministic_mode() bool {
	return cuda.get_deterministic_mode()
}

pub fn gpu_get_moe_ballot_verify_enabled() int {
	return cuda.get_moe_ballot_verify_enabled()
}

pub fn gpu_get_moe_lda_enabled() int {
	return cuda.get_moe_lda_enabled()
}

pub fn gpu_get_nvfp4_4over6_enabled() int {
	return cuda.get_nvfp4_4over6_enabled()
}

pub fn gpu_get_prefill_nvfp4_enabled() int {
	return cuda.get_prefill_nvfp4_enabled()
}

pub fn gpu_is_cuda_enabled() bool {
	return cuda.is_cuda_enabled()
}

pub fn gpu_memcpy_async(dst voidptr, src voidptr, bytes u64, kind int, stream cuda.Stream) int {
	return cuda.memcpy_async(dst, src, bytes, kind, stream)
}

pub fn gpu_set_moe_ballot_verify_enabled(enabled int) {
	cuda.set_moe_ballot_verify_enabled(enabled)
}

pub fn gpu_set_moe_lda_enabled(en int) {
	cuda.set_moe_lda_enabled(en)
}

pub fn gpu_set_nvfp4_4over6_enabled(en int) {
	cuda.set_nvfp4_4over6_enabled(en)
}

pub fn gpu_set_pdl_enabled(en int) {
	cuda.set_pdl_enabled(en)
}

pub fn gpu_stream_synchronize(stream cuda.Stream) int {
	return cuda.stream_synchronize(stream)
}
