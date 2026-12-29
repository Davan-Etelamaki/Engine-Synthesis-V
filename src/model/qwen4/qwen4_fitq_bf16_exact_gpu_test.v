module qwen4

// Scope: FITQ exact BF16 records through the production weight preload path.
// Targets: fitq_preload_weights, fitq_stage_engine_bytes.
// Invariants: exact BF16 weight payloads are widened to IEEE F16 in the weight
// arena (BF16 1.0 => F16 0x3c00), matching ShardLoader.stage_loc_to_device;
// raw BF16 bytes (1.0 read as 1.875) must never reach F16 kernels.

import crypto.sha256
import cuda
import model.adapters
import loader.manifest as loader_manifest
import loader.runtime
import model.qwen4.runtime as q4rt
import os

fn fitq_bf16_test_writer(path string, names_json string, meta_extra string, name string, data []u8) ! {
	// name: dtype BF16 shape [2] exact payload at offset 0
	tensor_json := '{"dtype":"BF16","kind":"exact","layer":-1,"parts":{"data":[0,${data.len}]},"role":"weight","shape":[2]}'
	tensors_json := '{"${name}":${tensor_json}}'
	ts_json := '{"${name}":"${sha256.sum(data).hex()}"}'
	weights_sha := sha256.sum('{"tensor_sha256":${ts_json},"tensors":${tensors_json}}'.bytes()).hex()
	mut sig_buf := []string{len: 64, init: '0'}
	placeholder := sig_buf.join('')
	text := '{"format":"FITQ","meta":{"names":${names_json},${meta_extra}"partial":null,"signature":"${placeholder}","snapshot":"1.0","tensor_sha256":${ts_json},"weights_sha256":"${weights_sha}"},"tensors":${tensors_json},"version":1}'
	pad := (64 - (16 + text.len) % 64) % 64
	sig := sha256.sum(text.bytes()).hex()
	idx := text.index('"signature":"') or { return error('signature placeholder missing') }
	final_hdr := text[..idx + '"signature":"'.len] + sig + text[idx + '"signature":"'.len + 64..] + ' '.repeat(pad)
	mut out := []u8{}
	out << 'FITQ'.bytes()
	out << [u8(1), 0, 0, 0]
	hl := u64(final_hdr.len)
	for i in 0..8 {
		out << u8((hl >> (i * 8)) & 0xff)
	}
	out << final_hdr.bytes()
	out << data
	os.write_file(path, out.bytestr())!
}

fn test_fitq_exact_bf16_preload_widens_to_f16_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	tmp := os.join_path(os.temp_dir(), 'es_fitq_bf16_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	config := '{"model_type":"qwen4_exp","hidden_size":4,"intermediate_size":4,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":4,"rotary_dim":4,"vocab_size":4,"max_position_embeddings":16,"original_max_position_embeddings":16,"num_experts":0,"full_attention_interval":1}'
	os.write_file(os.join_path(tmp, 'config.json'), config)!
	os.write_file(os.join_path(tmp, 'tokenizer.json'), '{}')!
	os.write_file(os.join_path(tmp, 'tokenizer_config.json'), '{}')!
	os.write_file(os.join_path(tmp, 'fitq_stats.json'), '{"stats":{}}')!
	// BF16 1.0 = 0x3f80, -2.0 = 0xc000 (little-endian on disk).
	payload := [u8(0x80), u8(0x3f), u8(0x00), u8(0xc0)]
	names_json := '{"embedding":"w","experts":"experts","head":"w","layers":"model.layers."}'
	cfg_sha := sha256.sum(config.bytes()).hex()
	mut sf := []string{}
	for fname in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'fitq_stats.json'] {
		raw := os.read_file(os.join_path(tmp, fname))!
		sf << '"${fname}":{"bytes":${raw.len},"sha256":"${sha256.sum(raw.bytes()).hex()}"}'
	}
	meta_extra := '"model":{"model_type":"qwen4_exp","config_sha256":"${cfg_sha}"},"source_files":{${sf.join(',')}},'
	fitq_bf16_test_writer(os.join_path(tmp, 'model.fitq'), names_json, meta_extra, 'w', payload) or { panic(err) }
	manifest := runtime.load_model_manifest(tmp) or { panic(err) }
	assert loader_manifest.fitq_manifest_is_fitq(&manifest)
	sp := cuda.new_stream_pair()
	mut ar := &q4rt.Qwen4Arenas{
		manifest: manifest
		streams:  sp
	}
	mut m := Qwen4ExpModel{
		manifest:      manifest
		streams:       sp
		arenas:        ar
		weight_loader: &q4rt.Qwen4WeightLoader{
			arenas: ar
		}
	}
	defer {
		m.streams.destroy()
	}
	m.weight_loader.fitq_weights.active = true
	m.weight_loader.fitq_weights.fitq_file = manifest.fitq_open() or { panic(err) }
	// Production non-dry-run staging into a real device weight arena.
	wdev := cuda.malloc_device(256) or { panic(err) }
	defer {
		cuda.free_device(wdev)
	}
	mut sl := runtime.new_shard_loader(manifest, &m.device_arena, false)
	sl.weight_base = wdev
	sl.weight_limit = 256
	m.sync_to_arenas()
	staged := m.weight_loader.fitq_preload_weights(mut sl) or { panic(err) }
	assert staged == 1
	mut out := []u8{len: 4}
	assert m.streams.dma_d2h_sync(out.data, wdev, 4) == 0
	f16_one := u16(out[0]) | (u16(out[1]) << 8)
	f16_mtwo := u16(out[2]) | (u16(out[3]) << 8)
	assert f16_one == adapters.f32_to_f16_bits(f32(1.0)), 'exact BF16 1.0 must be staged as F16 1.0 (0x3c00), got 0x${f16_one:x}'
	assert f16_one != u16(0x3f80), 'raw BF16 bits must not leak into F16 arena'
	assert f16_mtwo == adapters.f32_to_f16_bits(f32(-2.0))
}
