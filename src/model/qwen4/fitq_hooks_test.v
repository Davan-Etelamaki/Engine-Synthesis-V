module qwen4

// Scope: FITQ model-path hooks for NemoChonk (weight manifest + arena preload) and standalone
// DFlash drafter decode. Targets: fitq_preload_weights, fitq_stage_engine_bits, load_fitq_model_manifest,
// dflash_drafter_tensor_bytes. Invariants: real FITQ decode feeds the engine arena without raw shard reads.

import config as cfgmod
import crypto.sha256
import loader.fitq
import loader.manifest as loader_manifest
import loader.runtime
import model.dflash
import model.qwen4.runtime as q4rt
import os

struct HnSpec {
	name  string
	dtype string
	shape []i64
	data  []u8
	role  string
}

fn hn_tensor_json(s HnSpec, off u64) string {
	mut sh := []string{}
	for d in s.shape {
		sh << '${d}'
	}
	return '{"dtype":"${s.dtype}","kind":"exact","layer":-1,"parts":{"data":[${off},${s.data.len}]},"role":"${s.role}","shape":[${sh.join(',')}]}'
}

fn hn_write_exact_fitq(path string, names_json string, meta_extra string, specs []HnSpec) ! {
	mut payload := []u8{}
	mut ent := []string{}
	mut ts_ent := []string{}
	mut ordered := specs.clone()
	ordered.sort(a.name < b.name)
	for s in ordered {
		if payload.len > 0 {
			pad := (64 - payload.len % 64) % 64
			for _ in 0 .. pad {
				payload << u8(0)
			}
		}
		off := u64(payload.len)
		payload << s.data
		ent << '"${s.name}":${hn_tensor_json(s, off)}'
		ts_ent << '"${s.name}":"${sha256.sum(s.data).hex()}"'
	}
	tensors_json := '{' + ent.join(',') + '}'
	ts_json := '{' + ts_ent.join(',') + '}'
	weights_sha := sha256.sum('{"tensor_sha256":${ts_json},"tensors":${tensors_json}}'.bytes()).hex()
	mut sig_buf := []string{len: 64, init: '0'}
	sig_placeholder := sig_buf.join('')
	text := '{"format":"FITQ","meta":{"names":${names_json},${meta_extra}"partial":null,"signature":"${sig_placeholder}","snapshot":"1.0","tensor_sha256":${ts_json},"weights_sha256":"${weights_sha}"},"tensors":${tensors_json},"version":1}'
	pad := (64 - (16 + text.len) % 64) % 64
	mut full := text + ' '.repeat(pad)
	sig := sha256.sum(text.bytes()).hex()
	idx := text.index('"signature":"') or { return error('signature placeholder missing') }
	mut final_hdr := text[..idx + '"signature":"'.len] + sig + text[idx + '"signature":"'.len + 64..] + ' '.repeat(pad)
	mut out := []u8{}
	out << 'FITQ'.bytes()
	out << [u8(1), 0, 0, 0]
	hl := u64(final_hdr.len)
	for i := 0; i < 8; i++ {
		out << u8((hl >> (i * 8)) & 0xff)
	}
	out << final_hdr.bytes()
	out << payload
	os.write_file(path, out.bytestr()) or { return error('write ${path}: ${err}') }
}

fn hn_i64_bytes(vals []i64) []u8 {
	mut out := []u8{len: vals.len * 8}
	for i, v in vals {
		u := u64(v)
		for j := 0; j < 8; j++ {
			out[i * 8 + j] = u8((u >> (j * 8)) & 0xff)
		}
	}
	return out
}

fn hn_f16_bytes(vals []u16) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		out[i * 2] = u8(v & 0xff)
		out[i * 2 + 1] = u8(v >> 8)
	}
	return out
}

fn test_fitq_nemochonk_manifest_and_preload() {
	tmp := os.join_path(os.temp_dir(), 'es_fitq_nc_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	config := '{"model_type":"nemochonk","hidden_size":4,"intermediate_size":4,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"vocab_size":4,"moe_intermediate_size":4,"num_experts":1}'
	os.write_file(os.join_path(tmp, 'config.json'), config) or { panic(err) }
	os.write_file(os.join_path(tmp, 'tokenizer.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(tmp, 'tokenizer_config.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(tmp, 'fitq_stats.json'), '{"stats":{}}') or { panic(err) }
	embed := hn_f16_bytes([u16(0x3c00), u16(0x4000), u16(0x4200), u16(0x4400), u16(0x4500), u16(0x4600),
		u16(0x4700), u16(0x4800), u16(0x4900), u16(0x4a00), u16(0x4b00), u16(0x4c00), u16(0x4d00),
		u16(0x4e00), u16(0x4f00), u16(0x5000)])
	wq := hn_f16_bytes([u16(0x3c00), u16(0), u16(0x3c00), u16(0), u16(0), u16(0x3c00), u16(0), u16(0x3c00),
		u16(0x3c00), u16(0), u16(0x3c00), u16(0), u16(0), u16(0x3c00), u16(0), u16(0x3c00)])
	w1 := hn_f16_bytes([u16(0x3c00), u16(0), u16(0x3c00), u16(0), u16(0), u16(0x3c00), u16(0), u16(0x3c00),
		u16(0x3c00), u16(0), u16(0x3c00), u16(0), u16(0), u16(0x3c00), u16(0), u16(0x3c00)])
	w2 := hn_f16_bytes([u16(0x3c00), u16(0), u16(0x3c00), u16(0), u16(0), u16(0x3c00), u16(0), u16(0x3c00)])
	specs := [
		HnSpec{
			name:  'tok_embeddings.weight'
			dtype: 'F16'
			shape: [i64(4), i64(4)]
			data:  embed
			role:  'embedding'
		},
		HnSpec{
			name:  'model.layers.0.attention.wq.weight'
			dtype: 'F16'
			shape: [i64(4), i64(4)]
			data:  wq
			role:  'weight'
		},
		HnSpec{
			name:  'model.layers.0.ffn.experts.0.w1.weight'
			dtype: 'F16'
			shape: [i64(4), i64(4)]
			data:  w1
			role:  'weight'
		},
		HnSpec{
			name:  'model.layers.0.ffn.experts.0.w2.weight'
			dtype: 'F16'
			shape: [i64(2), i64(4)]
			data:  w2
			role:  'weight'
		},
		HnSpec{
			name:  'output.weight'
			dtype: 'F16'
			shape: [i64(4), i64(4)]
			data:  wq
			role:  'head'
		},
	]
	names_json := '{"embedding":"tok_embeddings.weight","experts":"ffn.experts","head":"output.weight","layers":"model.layers."}'
	cfg_sha := sha256.sum(config.bytes()).hex()
	mut sf := []string{}
	for fname in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'fitq_stats.json'] {
		raw := os.read_file(os.join_path(tmp, fname))!
		sf << '"${fname}":{"bytes":${raw.len},"sha256":"${sha256.sum(raw.bytes()).hex()}"}'
	}
	meta_extra := '"model":{"model_type":"nemochonk","config_sha256":"${cfg_sha}"},"source_files":{${sf.join(',')}},'
	hn_write_exact_fitq(os.join_path(tmp, 'model.fitq'), names_json, meta_extra, specs) or { panic(err) }

	manifest := runtime.load_model_manifest(tmp) or { panic(err) }
	assert loader_manifest.fitq_manifest_is_fitq(&manifest)
	assert manifest.cfg.model_type == 'nemochonk'
	// NemoChonk expert names w1/w2 pass through unchanged (no gate_proj split).
	assert manifest.find_tensor('model.layers.0.ffn.experts.0.w1.weight') != none
	assert manifest.find_tensor('model.layers.0.ffn.experts.0.w2.weight') != none
	assert manifest.find_tensor('model.layers.0.ffn.experts.0.w1.gate_proj.weight') == none

	cfg := cfgmod.RuntimeConfig{
		page_size:              16
		max_batch_size:         1
		contexts:               1
		max_seq_len:            64
		graph_buckets:          []
		gr_coop_enabled:        false
		lm_head_screen_enabled: false
		draft_lm_32k_enabled:   false
	}
	// Public production load path opens the FITQ container and stages rows
	// into the engine arena (no manual fitq_weights injection).
	mut m := build_qwen4_exp(cfg, manifest, 4.0) or { panic(err) }
	decoded := m.load_weights(true) or { panic(err) }
	assert decoded == 5
	assert m.weight_loader.fitq_weights.active
	mut total_bytes := u64(0)
	mut total_cursor := u64(0)
	for _, loc in manifest.tensor_index {
		total_bytes += loc.meta.length
		total_cursor += q4rt.fitq_align256(loc.meta.length)
	}
	assert total_bytes > 0 && total_cursor >= total_bytes
	m.sync_to_arenas()
	bits := m.weight_loader.fitq_decode_engine_f16('tok_embeddings.weight') or { panic(err) }
	assert bits.len == 16
	assert bits[0] == u16(0x3c00) && bits[15] == u16(0x5000)
}

fn test_dflash_fitq_tensor_decode_bytes() {
	vec := os.join_path(os.dir(@FILE), '..', '..', 'loader', 'fitq_vectors')
	df := fitq.fitq_open_file(os.join_path(vec, 'drafter.fitq')) or { panic(err) }
	assert df.has_drafter
	mut checked := 0
	for name in fitq.fitq_enumerate(&df) {
		info := fitq.fitq_tensor(&df, name) or { panic('missing ${name}') }
		if info.kind == .exact || info.kind == .signs {
			continue
		}
		loc := loader_manifest.TensorLoc{
			shard_path:  os.join_path(vec, 'drafter.fitq')
			data_offset: df.payload_offset
			meta:        loader_manifest.TensorMeta{
				name:   name
				dtype:  loader_manifest.fitq_decoded_dtype
				shape:  info.shape.clone()
				offset: u64(0)
				length: fitq_decoded_element_len(info.shape)
			}
		}
		raw := dflash.dflash_drafter_tensor_bytes(&df, true, name, loc) or { panic(err) }
		assert u64(raw.len) == loc.meta.length
		want := fitq.fitq_decode_tensor_f16_bits(&df, name) or { panic(err) }
		assert raw.len == want.len * 2
		assert raw[0] == u8(want[0] & 0xff) && raw[1] == u8(want[0] >> 8)
		checked++
	}
	assert checked > 0
}

fn fitq_decoded_element_len(shape []i64) u64 {
	mut n := u64(1)
	for d in shape {
		n *= u64(d)
	}
	return n * 2
}
