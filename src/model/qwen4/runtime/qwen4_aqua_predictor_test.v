module runtime

// Scope: AQUA predictor loading validation (mandatory fused tensors, shapes,
// finiteness, BF16->F16 widening).
// Targets: load_aqua_f16_tensor, load_aqua_predictors.
// Invariants: a predictor file missing fused.* fails at load (never at first
// forward); non-finite predictor values are rejected at load; BF16 1.0 becomes
// F16 1.0 rather than keeping raw BF16 bits.

import loader.manifest
import model.adapters
import model.qwen4.infra
import os

fn aqua_test_write_safetensors(path string, header string, data []u8) ! {
	mut out := []u8{}
	hl := u64(header.len)
	for i in 0..8 {
		out << u8((hl >> (i * 8)) & 0xff)
	}
	out << header.bytes()
	out << data
	os.write_file(path, out.bytestr())!
}

fn aqua_test_predictor_header(with_fused_weight bool, with_fused_bias bool) string {
	mut parts := []string{}
	// predict.weight [8,32] F16 = 512 bytes at offset 0
	parts << '"layers.0.predict.weight":{"dtype":"F16","shape":[8,32],"data_offsets":[0,512]}'
	// predict.bias [1,8] F16 = 16 bytes at offset 512
	parts << '"layers.0.predict.bias":{"dtype":"F16","shape":[1,8],"data_offsets":[512,528]}'
	mut off := 528
	if with_fused_weight {
		parts << '"layers.0.fused.weight":{"dtype":"F16","shape":[8,16],"data_offsets":[528,784]}'
		off = 784
	}
	if with_fused_bias {
		parts << '"layers.0.fused.bias":{"dtype":"F16","shape":[1,8],"data_offsets":[${off},${off + 16}]}'
		off += 16
	}
	return '{' + parts.join(',') + '}'
}

fn aqua_test_predictor_bytes(nan_predict bool, total_bytes int) []u8 {
	mut data := []u8{len: total_bytes}
	f16_one_val := adapters.f32_to_f16_bits(f32(0.125))
	for i := 0; i < total_bytes; i += 2 {
		data[i] = u8(f16_one_val & 0xff)
		data[i + 1] = u8((f16_one_val >> 8) & 0xff)
	}
	if nan_predict {
		// NaN f16 bits (0x7e00) in first element (little-endian).
		data[0] = 0x00
		data[1] = 0x7e
	}
	return data
}

fn aqua_test_model(path string) Qwen4WeightLoader {
	mut a := &Qwen4Arenas{
		manifest: manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				hidden_size:          16
				num_attention_heads:  1
				num_key_value_heads:  1
				head_dim:             8
				rotary_dim:           8
			}
		}
		layer_weights: [
			infra.LayerRuntimeWeights{
				idx:  0
				kind: .qsa_full_attention
			},
		]
	}
	mut wl := Qwen4WeightLoader{
		arenas: a
	}
	wl.aqua_state.enabled = true
	wl.aqua_state.predictor_path = path
	return wl
}

fn test_aqua_predictor_requires_fused_and_finite_tensors() {
	tmp := os.join_path(os.temp_dir(), 'es_aqua_pred_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	// Missing fused.weight.
	p1 := os.join_path(tmp, 'missing_fw.safetensors')
	aqua_test_write_safetensors(p1, aqua_test_predictor_header(false, false), aqua_test_predictor_bytes(false, 528)) or {
		panic(err)
	}
	mut m1 := aqua_test_model(p1)
	if _ := m1.load_aqua_predictors() {
		assert false, 'missing fused.weight must fail at load'
	} else {
		assert err.msg().contains('fused predictor tensor missing')
	}
	// fused.weight present but fused.bias missing.
	p2 := os.join_path(tmp, 'missing_fb.safetensors')
	aqua_test_write_safetensors(p2, aqua_test_predictor_header(true, false), aqua_test_predictor_bytes(false, 784)) or {
		panic(err)
	}
	mut m2 := aqua_test_model(p2)
	if _ := m2.load_aqua_predictors() {
		assert false, 'missing fused.bias must fail at load'
	} else {
		assert err.msg().contains('fused predictor tensor missing')
	}
	// Non-finite predictor value rejected at load.
	p3 := os.join_path(tmp, 'nan.safetensors')
	aqua_test_write_safetensors(p3, aqua_test_predictor_header(true, true), aqua_test_predictor_bytes(true, 800)) or {
		panic(err)
	}
	mut m3 := aqua_test_model(p3)
	if _ := m3.load_aqua_predictors() {
		assert false, 'non-finite predictor must fail at load'
	} else {
		assert err.msg().contains('non-finite')
	}
}

fn test_aqua_bf16_predictor_tensor_widens_to_f16() {
	tmp := os.join_path(os.temp_dir(), 'es_aqua_bf16_${os.getpid()}.safetensors')
	// BF16 1.0 = 0x3f80, -2.0 = 0xc000 (little-endian).
	hdr := '{"t":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]}}'
	data := [u8(0x80), u8(0x3f), u8(0x00), u8(0xc0)]
	aqua_test_write_safetensors(tmp, hdr, data) or { panic(err) }
	defer {
		os.rm(tmp) or {}
	}
	sf := manifest.open_safetensors_header(tmp) or { panic(err) }
	bits, rows, cols := load_aqua_f16_tensor(sf, 't') or { panic(err) }
	assert rows == 1 && cols == 2
	assert bits.len == 2
	assert bits[0] == adapters.f32_to_f16_bits(f32(1.0))
	assert bits[1] == adapters.f32_to_f16_bits(f32(-2.0))
}
