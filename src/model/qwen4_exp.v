module model

import config
import cuda
import loader

pub enum LayerKind {
	gated_delta_net
	qsa_full_attention
}

pub struct LayerSpec {
pub:
	idx         int
	kind        LayerKind
	has_qsa     bool
	has_moe     bool
	has_hc_mix  bool
	post_slot_b bool
}

pub struct Qwen4ExpModel {
pub:
	cfg      config.RuntimeConfig
	manifest loader.ModelManifest
	arena    loader.ArenaAllocator
	layers   []LayerSpec
	streams  cuda.StreamPair
	yarn_fac f32 = 1.5
}

pub fn build_qwen4_exp(cfg config.RuntimeConfig, manifest loader.ModelManifest, card_gib f64) !Qwen4ExpModel {
	n_layers := if manifest.cfg.num_hidden_layers > 0 { manifest.cfg.num_hidden_layers } else { 48 }
	mut layers := []LayerSpec{cap: n_layers}
	for i := 0; i < n_layers; i++ {
		// Qwen4Exp full_attention_interval=4 (layers 3, 7, ..., 47 are full QSA attention)
		is_full := (i + 1) % 4 == 0
		layers << LayerSpec{
			idx: i
			kind: if is_full { .qsa_full_attention } else { .gated_delta_net }
			has_qsa: is_full
			has_moe: true
			has_hc_mix: true
			post_slot_b: (i % 2) == 1
		}
	}
	arena := loader.plan_model_arenas(manifest, cfg.max_batch_size, cfg.max_seq_len, 12480, card_gib)!
	return Qwen4ExpModel{
		cfg: cfg
		manifest: manifest
		arena: arena
		layers: layers
		streams: cuda.new_stream_pair()
	}
}

pub fn (m &Qwen4ExpModel) trace_layers() {
	mut gdn_n := 0
	mut attn_n := 0
	for l in m.layers {
		if l.kind == .gated_delta_net {
			gdn_n++
		} else {
			attn_n++
		}
	}
	total_gib := f64(m.arena.cursor) / f64(u64(1) << 30)
	println('[trace] Qwen4ExpModel layers=${m.layers.len} (gdn=${gdn_n}, qsa_attn=${attn_n}) yarn=${m.yarn_fac}x loop_passes=${m.cfg.loop_passes}')
	for r in m.arena.regions {
		off_m := f64(r.offset) / f64(u64(1) << 20)
		sz_m := f64(r.size) / f64(u64(1) << 20)
		println('[trace]   arena ${r.name:-28s} off=${off_m:8.1f} MiB  size=${sz_m:8.1f} MiB')
	}
	println('[trace] total_arena=${total_gib:.2f} GiB / ${f64(m.arena.total_budget) / f64(u64(1) << 30):.2f} GiB')
}
