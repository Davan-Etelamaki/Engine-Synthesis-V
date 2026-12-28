// Test suite for atomic BF16 KV/gist spill codec (write_bf16_kv_spill_atomic
// and read_bf16_kv_spill_verified): verifies magic header, CRC32C integrity,
// model+ctx fingerprint enforcement, ~50% BF16 vs FP32 storage reduction,
// tamper rejection, and exact on-reload per-row/total L2 norm recomputation.
module storage

import math
import os

fn test_bf16_kv_spill_atomic_roundtrip_compression_and_l2_norms() {
	tmp_dir := '/tmp/es_bf16_kv_spill_test_${os.getpid()}'
	os.mkdir_all(tmp_dir) or { panic('mkdir failed: ${err}') }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	spill_path := os.join_path(tmp_dir, 'ctx_001.bf16kv')
	rows := 4
	cols := 32
	mut data := []f32{len: rows * cols}
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			// Values representable cleanly in BF16 (multiples of 0.25).
			data[r * cols + c] = f32((r + 1) * 2 - (c % 5)) * f32(0.25)
		}
	}

	meta := write_bf16_kv_spill_atomic(spill_path, 'model-fp-abc', 'ctx-fp-001', rows, cols, data) or {
		panic('write_bf16_kv_spill_atomic failed: ${err}')
	}
	// Exact 50% payload reduction vs FP32.
	assert meta.payload_bytes == u64(rows * cols * 2)
	assert meta.fp32_equiv_bytes == u64(rows * cols * 4)
	assert meta.payload_bytes * 2 == meta.fp32_equiv_bytes
	// File created mode 0600 and zero leftover .tmp files after atomic rename/exchange.
	st := os.stat(spill_path) or { panic('stat failed: ${err}') }
	assert (st.mode & 0o777) == 0o600
	entries := os.ls(tmp_dir) or { panic('ls failed: ${err}') }
	for entry in entries {
		assert !entry.ends_with('.tmp')
	}
	// Overwriting an existing spill file exercises atomic RENAME_EXCHANGE cleanly.
	_ = write_bf16_kv_spill_atomic(spill_path, 'model-fp-abc', 'ctx-fp-001', rows, cols, data) or {
		panic('overwrite write_bf16_kv_spill_atomic failed: ${err}')
	}
	st2 := os.stat(spill_path) or { panic('stat2 failed: ${err}') }
	assert (st2.mode & 0o777) == 0o600
	entries2 := os.ls(tmp_dir) or { panic('ls2 failed: ${err}') }
	for entry in entries2 {
		assert !entry.ends_with('.tmp')
	}

	loaded := read_bf16_kv_spill_verified(spill_path, 'model-fp-abc', 'ctx-fp-001') or {
		panic('read_bf16_kv_spill_verified failed: ${err}')
	}
	assert loaded.meta.rows == rows && loaded.meta.cols == cols
	assert loaded.meta.crc32 == meta.crc32
	assert loaded.fp32_values.len == data.len
	assert loaded.row_l2_norms.len == rows

	// Verify exact BF16 values and recomputed per-row + total L2 norms.
	mut expected_total_sq := 0.0
	for r := 0; r < rows; r++ {
		mut row_sq := 0.0
		for c := 0; c < cols; c++ {
			idx := r * cols + c
			assert math.abs(f64(loaded.fp32_values[idx] - data[idx])) < 1e-6
			row_sq += f64(loaded.fp32_values[idx]) * f64(loaded.fp32_values[idx])
		}
		assert math.abs(f64(loaded.row_l2_norms[r]) - math.sqrt(row_sq)) < 1e-5
		expected_total_sq += row_sq
	}
	assert math.abs(loaded.total_l2_norm - math.sqrt(expected_total_sq)) < 1e-5
}

fn test_bf16_kv_spill_rejects_fingerprint_drift_and_crc_tamper() {
	tmp_dir := '/tmp/es_bf16_kv_spill_neg_${os.getpid()}'
	os.mkdir_all(tmp_dir) or { panic('mkdir failed: ${err}') }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	spill_path := os.join_path(tmp_dir, 'ctx_neg.bf16kv')
	data := [f32(1.0), -2.0, 3.5, 0.5, -1.25, 4.0]
	_ = write_bf16_kv_spill_atomic(spill_path, 'model-A', 'ctx-1', 2, 3, data) or {
		panic('write failed: ${err}')
	}

	// Model fingerprint mismatch fails closed.
	mut model_err := false
	_ = read_bf16_kv_spill_verified(spill_path, 'model-B', 'ctx-1') or {
		model_err = true
		Bf16KvSpillData{}
	}
	assert model_err

	// Context fingerprint mismatch fails closed.
	mut ctx_err := false
	_ = read_bf16_kv_spill_verified(spill_path, 'model-A', 'ctx-2') or {
		ctx_err = true
		Bf16KvSpillData{}
	}
	assert ctx_err

	// Single-bit flip in BF16 payload is caught by CRC32C.
	mut raw := os.read_bytes(spill_path) or { panic('read raw failed: ${err}') }
	raw[raw.len - 1] ^= u8(0x01)
	os.write_file_array(spill_path, raw) or { panic('write tampered failed: ${err}') }
	mut crc_err := false
	_ = read_bf16_kv_spill_verified(spill_path, 'model-A', 'ctx-1') or {
		crc_err = true
		Bf16KvSpillData{}
	}
	assert crc_err

	// Non-finite input is rejected fail-closed at write time.
	mut nan_err := false
	_ = write_bf16_kv_spill_atomic(spill_path, 'model-A', 'ctx-1', 1, 2, [f32(1.0), f32(math.nan())]) or {
		nan_err = true
		Bf16KvSpillMeta{}
	}
	assert nan_err

	// Symlink read and symlink overwrite targets must both fail closed.
	sym_path := os.join_path(tmp_dir, 'sym_ctx.bf16kv')
	os.symlink(spill_path, sym_path) or { panic('symlink failed: ${err}') }
	mut sym_read_err := false
	_ = read_bf16_kv_spill_verified(sym_path, 'model-A', 'ctx-1') or {
		sym_read_err = true
		Bf16KvSpillData{}
	}
	assert sym_read_err
	mut sym_write_err := false
	_ = write_bf16_kv_spill_atomic(sym_path, 'model-A', 'ctx-1', 2, 3, data) or {
		sym_write_err = true
		Bf16KvSpillMeta{}
	}
	assert sym_write_err
}
