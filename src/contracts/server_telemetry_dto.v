// Pure L0 server telemetry DTOs, multimodal span metadata, and embedding engine port.
// Zero C/FFI declarations, #flag directives, or OS I/O.
module contracts

pub struct KvTierTelemetrySnapshot {
pub:
	used_pages        int
	total_pages       int
	ram_pages         int
	disk_pages        int
	disk_bytes        u64
	kv_vram_bytes     u64
	radix_index_bytes u64
	evicted_pages     u64
	page_size         int
	disk_encrypted    bool
}

pub struct InfraTelemetryCounts {
pub:
	buffer_acquires u64
	buffer_hits     u64
	buffer_releases u64
	buffer_pooled   int
}

pub struct StageBreakdownDto {
pub:
	enabled           bool
	embed_ms          f64
	attn_ms           f64
	gdn_ms            f64
	moe_ms            f64
	ple_ms            f64
	lm_head_ms        f64
	gr_mix_ms         f64
	gdn_proj_ms       f64
	gdn_recur_ms      f64
	qsa_proj_ms       f64
	qsa_attn_ms       f64
	moe_route_ms      f64
	moe_experts_ms    f64
	shared_expert_ms  f64
	lm_head_sample_ms f64
	total_ms          f64
}

pub struct ImageEmbedSpan {
pub:
	start_pos  int
	num_tokens int
	grid_t     int
	grid_h     int
	grid_w     int
	embeds_f16 []u16
	img_hash   u64
}

// Explicit retrieval task for embedding encoders. Pooling is independent of this value.
pub enum Eg2EncodeTask {
	query
	document
}

// EmbeddingEnginePort decouples L5 server.protocols.openai from L3 model.embed.
pub interface EmbeddingEnginePort {
	encode_embeddings(texts []string, dimensions int) ![][]f32
	encode_embeddings_task(texts []string, dimensions int, task Eg2EncodeTask) ![][]f32
	encode_queries(queries []string, dimensions int) ![][]f32
	encode_documents(titles []string, contents []string, dimensions int) ![][]f32
	decode_token_ids(ids []u32) string
	get_pooling_mode() string
mut:
	set_pooling_mode(mode string)
}

pub type EmbeddingLoaderFn = fn (model_dir string, pooling_mode string) !EmbeddingEnginePort
