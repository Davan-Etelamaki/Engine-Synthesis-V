// Thin L4 scheduler core facade re-exporting scheduler.core, scheduler.policy,
// and runtime-policy helpers from lower layers with zero storage/server imports.
module scheduler

import cognition.policy as cog_policy
import config
import draft.store as draft_store
import kv.codecs as kv_codecs
import kv.core as kv_core
import model.dflash
import multimodal
import scheduler.core as sched_core
import scheduler.policy as sched_policy

pub type Scheduler = sched_core.Scheduler
pub type SchedulerMetrics = sched_core.SchedulerMetrics
pub type OwnerLoop = sched_core.OwnerLoop
pub type SubmitReq = sched_core.SubmitReq
pub type StepOutput = sched_core.StepOutput
pub type SchedMode = sched_core.SchedMode
pub type ForwardFn = fn (sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput
pub type ForwardVerifyInput = sched_core.ForwardVerifyInput
pub type ForwardVerifyOutput = sched_core.ForwardVerifyOutput
pub type HostKvStage = sched_core.HostKvStage
pub type StopClipper = sched_core.StopClipper
pub type StreamDecoder = sched_core.StreamDecoder
pub type FrameOut = sched_core.FrameOut

pub type RequestBudgetInput = sched_policy.RequestBudgetInput
pub type RequestContextBudget = sched_policy.RequestContextBudget

pub type BraidKvManager = kv_core.BraidKvManager
pub type GuestModeGuard = kv_codecs.GuestModeGuard
pub type ElasticVisionController = multimodal.ElasticVisionController

pub fn new_scheduler(cfg_store &config.ConfigStore, store &draft_store.MmapStore, pt &kv_core.PageTable) Scheduler {
	return sched_core.new_scheduler(cfg_store, store, pt)
}

pub fn new_owner_loop(sched &Scheduler, mode SchedMode) &OwnerLoop {
	return sched_core.new_owner_loop(sched, mode)
}

pub fn new_stop_clipper(stops []string) StopClipper {
	return sched_core.new_stop_clipper(stops)
}

pub fn new_stream_decoder(job_id int, stops []string) StreamDecoder {
	return sched_core.new_stream_decoder(job_id, stops)
}

pub fn compute_request_context_budget(inp RequestBudgetInput) RequestContextBudget {
	return sched_policy.compute_request_context_budget(inp)
}

pub fn braid_bw_from_probe(read_bw_mb_s f64, read_lat_us f64, bytes_per_block f64) kv_core.BraidTierBandwidthModel {
	return kv_core.braid_bw_from_probe(read_bw_mb_s, read_lat_us, bytes_per_block)
}

pub fn default_braid_compute_model(gpu_class string) kv_core.BraidComputeModel {
	return kv_core.default_braid_compute_model(gpu_class)
}

pub fn new_braid_kv_manager(mc kv_core.BraidComputeModel, ml kv_core.BraidTierBandwidthModel) &BraidKvManager {
	return kv_core.new_braid_kv_manager(mc, ml)
}

pub fn new_guest_mode_guard(max_spill_bytes u64) GuestModeGuard {
	return kv_codecs.new_guest_mode_guard(max_spill_bytes)
}

pub fn should_run_as_guest(inp kv_core.GuestModeTriggerInput) bool {
	return kv_core.should_run_as_guest(inp)
}

pub fn new_elastic_vision_controller(vision_need_mb int, expert_cache_mb int, min_expert_cache_mb int, idle_timeout_ms i64) ElasticVisionController {
	return multimodal.new_elastic_vision_controller(vision_need_mb, expert_cache_mb,
		min_expert_cache_mb, idle_timeout_ms)
}

pub fn should_bypass_prefix_cache(spans []multimodal.ImageSpanMeta, force_bypass_multimodal bool) bool {
	return multimodal.should_bypass_prefix_cache(spans, force_bypass_multimodal)
}

pub fn should_keep_decoded_stream(first_forced_at int, finish_reason string) bool {
	return cog_policy.should_keep_decoded_stream(first_forced_at, finish_reason)
}

pub fn compute_chosen_token_nll(chosen_logit f32, cand_logits []f32, in_cand bool) (f32, bool) {
	return cog_policy.compute_chosen_token_nll(chosen_logit, cand_logits, in_cand)
}

// should_dispatch_dflash_tree_verify gates DFlash speculative tree verification.
// Fail-closed while grammar masking is active or while thinking control is in a
// `<think>` block: callers currently pass only `gbnf_engaged` (false prior to
// `</think>` even when a deferred `after_think` grammar is attached) and do not
// yet trim accepted tree tokens or activate post-`</think>` bitmasks intra-batch.
pub fn should_dispatch_dflash_tree_verify(spec_tree_enabled bool, kv_codec string, is_dry bool, is_prefill bool, draft_len int, parents_len int, loop_passes int, want_logprobs bool, logit_bias_len int, has_grammar bool, temp f32, eff_temp f32, rep_pen f32, pres_pen f32, freq_pen f32, has_think_ctrl bool, in_thinking bool, think_budget int, think_used int, batch_len int) bool {
	if has_grammar || (has_think_ctrl && in_thinking) {
		return false
	}
	if has_think_ctrl && (think_used < 0 || think_budget < 0) {
		return false
	}
	return dflash.should_dispatch_dflash_tree_verify(spec_tree_enabled, kv_codec, is_dry,
		is_prefill, draft_len, parents_len, loop_passes, want_logprobs, logit_bias_len,
		has_grammar, temp, eff_temp, rep_pen, pres_pen, freq_pen, has_think_ctrl,
		in_thinking, think_budget, think_used, batch_len)
}

pub fn dflash_effective_tap_cap(tap_cap_rows int) int {
	return dflash.dflash_effective_tap_cap(tap_cap_rows)
}

pub fn ev_rowcost_trim(draft_tokens []u32, draft_probs []f32, row_cost f32, thresh f32) ([]u32, []f32) {
	return dflash.ev_rowcost_trim(draft_tokens, draft_probs, row_cost, thresh)
}

pub fn truncate_tree_accepted_on_stop(acc []u32, bonus u32, stop_ids []u32) ([]u32, u32, bool) {
	return dflash.truncate_tree_accepted_on_stop(acc, bonus, stop_ids)
}
