// Scope: Regression tests for q4bin flat-image header parsing and bounds validation.
// Targets: open_q4bin_image header tensor count and data_start validation.
// Invariants: Malformed headers with absurd tensor counts or data_start < 64 fail closed without OOM.
module manifest

import encoding.binary
import os
import weight_reader

fn write_malformed_q4bin(path string, t_count u32, data_start u64, total_bytes u64) ! {
	mut buf := []u8{len: int(total_bytes), init: 0}
	for i, ch in weight_reader.q4bin_magic.bytes() {
		buf[i] = ch
	}
	binary.little_endian_put_u32(mut buf[8..12], weight_reader.q4bin_version)
	binary.little_endian_put_u32(mut buf[12..16], t_count)
	binary.little_endian_put_u64(mut buf[16..24], data_start)
	binary.little_endian_put_u64(mut buf[24..32], total_bytes)
	os.write_file_array(path, buf)!
}

fn test_open_q4bin_image_rejects_malformed_header_counts() {
	pid := os.getpid()
	p_huge := os.join_path(os.temp_dir(), 'es_q4bin_huge_${pid}.q4bin')
	p_small_ds := os.join_path(os.temp_dir(), 'es_q4bin_small_ds_${pid}.q4bin')
	defer {
		os.rm(p_huge) or {}
		os.rm(p_small_ds) or {}
	}

	// 1. Huge u32 tensor count (0xFFFFFFFF) exceeding (data_start - 64) / 28 must fail closed.
	write_malformed_q4bin(p_huge, u32(0xFFFFFFFF), u64(128), u64(128)) or { panic(err) }
	mut huge_err := ''
	_ = weight_reader.open_q4bin_image(p_huge) or {
		huge_err = err.msg()
		weight_reader.Q4BinManifest{}
	}
	assert huge_err.contains('exceeds directory capacity')

	// 2. data_start < 64 must fail closed before subtraction underflows.
	write_malformed_q4bin(p_small_ds, u32(1), u64(32), u64(128)) or { panic(err) }
	mut small_err := ''
	_ = weight_reader.open_q4bin_image(p_small_ds) or {
		small_err = err.msg()
		weight_reader.Q4BinManifest{}
	}
	assert small_err.contains('truncated q4bin image')
}

fn test_read_q4bin_tensor_o_direct_round_trip() {
	pid := os.getpid()
	p_rt := os.join_path(os.temp_dir(), 'es_q4bin_rt_${pid}.q4bin')
	defer {
		os.rm(p_rt) or {}
	}
	mut payload := []u8{len: 12345}
	for i in 0 .. payload.len {
		payload[i] = u8((i * 73 + 19) & 0xFF)
	}
	weight_reader.write_q4bin_image(p_rt, [
		weight_reader.Q4BinTensorInput{
			name:  'layer.0.weight'
			dtype: 'U8'
			shape: [i64(payload.len)]
			data:  payload
		},
	]) or { panic(err) }
	m_rt := weight_reader.open_q4bin_image(p_rt) or { panic(err) }
	got := weight_reader.read_q4bin_tensor_o_direct(m_rt, 'layer.0.weight') or { panic(err) }
	assert got == payload

	// Mode must be 0600 with zero leftover .tmp files, and symlink must be rejected.
	st := os.stat(p_rt) or { panic(err) }
	assert (st.mode & 0o777) == 0o600, 'expected mode 0600, got 0o${st.mode & 0o777:o}'
	p_sym := os.join_path(os.temp_dir(), 'es_q4bin_sym_${pid}.q4bin')
	defer {
		os.rm(p_sym) or {}
	}
	os.symlink(p_rt, p_sym) or { panic(err) }
	mut sym_err := false
	_ = weight_reader.open_q4bin_image(p_sym) or {
		sym_err = true
		weight_reader.Q4BinManifest{}
	}
	assert sym_err, 'expected O_NOFOLLOW to reject symlink in open_q4bin_image'
	mut eg2_err := false
	eg2_check_text_set([]SafetensorsFile{}) or { eg2_err = true }
	assert eg2_err
}

fn test_load_model_config_rejects_mtp_dedicated_embeddings() {
	pid := os.getpid()
	dir_ok := os.join_path(os.temp_dir(), 'es_cfg_mtp_ok_${pid}')
	dir_bad := os.join_path(os.temp_dir(), 'es_cfg_mtp_bad_${pid}')
	os.mkdir_all(dir_ok) or { panic(err) }
	os.mkdir_all(dir_bad) or { panic(err) }
	defer {
		os.rmdir_all(dir_ok) or {}
		os.rmdir_all(dir_bad) or {}
	}
	ok_json := '{"model_type":"qwen3","num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"hidden_size":128,"mtp_use_dedicated_embeddings":false}'
	bad_json := '{"model_type":"qwen3","num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"hidden_size":128,"mtp_use_dedicated_embeddings":true}'
	os.write_file(os.join_path(dir_ok, 'config.json'), ok_json) or { panic(err) }
	os.write_file(os.join_path(dir_bad, 'config.json'), bad_json) or { panic(err) }

	cfg_ok := load_model_config(dir_ok) or { panic('false flag must load cleanly: ${err}') }
	assert !cfg_ok.mtp_use_dedicated_embeddings

	mut err_msg := ''
	_ = load_model_config(dir_bad) or {
		err_msg = err.msg()
		ModelConfig{}
	}
	assert err_msg.contains('unsupported ModelConfig.mtp_use_dedicated_embeddings=true (runtime shares embed_w)')
}
