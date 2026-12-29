// Thin L4 scheduler KV, draft-store mmap, and multimodal facade re-exporting
// kv.core (incl. storage facade), kv.codecs, draft.store, and multimodal.
module scheduler

import draft.store as draft_store
import kv.codecs as kv_codecs
import kv.core as kv_core
import multimodal

pub type PageTable = kv_core.PageTable
pub type PrefixEvictPolicy = kv_core.PrefixEvictPolicy
pub type DiskTier = kv_core.DiskTier
pub type SessionSpillVault = kv_core.SessionSpillVault
pub type NativeMemoryStore = kv_core.NativeMemoryStore
pub type MmapStore = draft_store.MmapStore
pub type SgfOrbitalController = kv_codecs.SgfOrbitalController

pub fn new_disk_tier(dir string, max_mb int) DiskTier {
	return kv_core.new_disk_tier(dir, max_mb)
}

pub fn new_session_spill_vault(dir string) SessionSpillVault {
	return kv_core.new_session_spill_vault(dir)
}

pub fn new_native_memory_store(data_dir string) !&NativeMemoryStore {
	return kv_core.new_native_memory_store(data_dir)!
}

pub fn has_memory_tool_name(tool_names []string) bool {
	return kv_core.has_memory_tool_name(tool_names)
}

pub fn new_mmap_store(path string, cap int) MmapStore {
	return draft_store.new_mmap_store(path, cap)
}

pub fn open_mmap_file(path string, cap int) !MmapStore {
	return draft_store.open_mmap_file(path, cap)!
}

pub fn new_sgf_orbital_controller(cfg kv_codecs.SgfConfig, store &NativeMemoryStore) &SgfOrbitalController {
	return kv_codecs.new_sgf_orbital_controller(cfg, store)
}

pub fn offload_compacted_turns_to_sgf(mut ctrl SgfOrbitalController, conv_id string, dropped_turns []kv_codecs.CompactionTurn, base_pos int) int {
	return kv_codecs.offload_compacted_turns_to_sgf(mut ctrl, conv_id, dropped_turns,
		base_pos)
}

pub fn build_multimodal_radix_keys_u64(prompt_ids []u32, spans []kv_core.RadixImageSpan) []u64 {
	return kv_core.build_multimodal_radix_keys_u64(prompt_ids, spans)
}

pub fn build_multimodal_radix_tokens(prompt_ids []u32, spans []kv_core.RadixImageSpan) []u32 {
	return kv_core.build_multimodal_radix_tokens(prompt_ids, spans)
}

pub fn audio_max_upload_bytes() int {
	return multimodal.audio_max_upload_bytes()
}

pub fn configure_asr_backend_from_env() !bool {
	return multimodal.configure_asr_backend_from_env()!
}

pub fn configure_tts_backend_from_env() !bool {
	return multimodal.configure_tts_backend_from_env()!
}

pub fn default_trigger_dominance_config() multimodal.TriggerDominanceConfig {
	return multimodal.default_trigger_dominance_config()
}

pub fn extract_document(filename string, mime string, raw []u8, limits multimodal.DocExtractLimits) !multimodal.DocExtractResult {
	return multimodal.extract_document(filename, mime, raw, limits)!
}

pub fn guard_image_or_note(bytes []u8, mode multimodal.ImageGuardMode) (bool, string) {
	return multimodal.guard_image_or_note(bytes, mode)
}

pub fn image_synthetic_token_ids(img_hash u64, num_tokens int) []u32 {
	return multimodal.image_synthetic_token_ids(img_hash, num_tokens)
}

pub fn parse_image_guard_mode(s string) multimodal.ImageGuardMode {
	return multimodal.parse_image_guard_mode(s)
}

pub fn score_indirect_injection_dominance(untrusted_payload string, model_response string, cfg multimodal.TriggerDominanceConfig) multimodal.TriggerDominanceResult {
	return multimodal.score_indirect_injection_dominance(untrusted_payload, model_response, cfg)
}

pub fn synthesize_tts_lfm3_wav(text string, voice string, sample_rate_in int, speed_in f64) ![]u8 {
	return multimodal.synthesize_tts_lfm3_wav(text, voice, sample_rate_in, speed_in)!
}

pub fn transcribe_audio_wav(raw []u8, language string) !multimodal.AudioAsrResult {
	return multimodal.transcribe_audio_wav(raw, language)!
}

pub fn transcribe_audio_wav_with_options(raw []u8, language string, include_mel bool) !multimodal.AudioAsrResult {
	return multimodal.transcribe_audio_wav_with_options(raw, language, include_mel)!
}
