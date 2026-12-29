module adapters

// Scope: real GPU activation capture via observe_hidden: poisoned device buffers
// with NaN canaries, f32 and f16 mean-pooling D2H readback, max_samples overflow,
// non-finite rejection, lifecycle reset, and GPU-capture -> calibrate direction.
// Targets: observe_hidden, begin_activation_capture, end_activation_capture,
// reset_activation_capture, activation_capture_count, calibrate_direction.
// Invariants: captured vector equals analytic row mean, canary bytes beyond the
// captured region are untouched, overflow/non-finite observations fail closed.

import cuda
import math

fn test_gpu_activation_capture_poisoned_f32_buffer_lifecycle() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	rows := 3
	hidden := 5
	elems := rows * hidden
	canary := 4
	// Poison entire device buffer with NaNs, then write real data only into the
	// captured region; trailing canary words must remain poisoned after capture.
	dev := cuda.malloc_device(u64(elems + canary) * 4) or { panic(err) }
	defer {
		cuda.free_device(dev)
	}
	mut poison := []f32{len: elems + canary, init: f32(math.nan())}
	assert sp.dma_h2d_sync(dev, poison.data, u64(poison.len) * 4) == 0
	mut data := []f32{len: elems}
	for r in 0 .. rows {
		for d in 0 .. hidden {
			data[r * hidden + d] = f32(f64(r + 1) * 1.0 + f64(d + 1) * 0.5)
		}
	}
	assert sp.dma_h2d_sync(dev, data.data, u64(elems) * 4) == 0

	mut rt := SteeringRuntime{}
	rt.begin_activation_capture(2, 1, 2) or { panic(err) }
	// Non-matching layer is ignored and does not consume a sample.
	rt.observe_hidden(3, dev, false, rows, hidden, sp) or { panic(err) }
	assert rt.activation_capture_count() == 0
	rt.observe_hidden(2, dev, false, rows, hidden, sp) or { panic(err) }
	assert rt.activation_capture_count() == 1
	assert rt.capture.pos_acts.len == 1
	assert rt.capture.neg_acts.len == 0
	for d in 0 .. hidden {
		// Mean over r=0..2 of (r+1 + (d+1)*0.5) = 2.0 + (d+1)*0.5.
		expected := 2.0 + f64(d + 1) * 0.5
		assert math.abs(f64(rt.capture.pos_acts[0][d]) - expected) <= 1e-5
	}
	// Verify head canary untouched via D2H readback of the trailing region.
	mut canary_host := []f32{len: canary}
	assert sp.dma_d2h_sync(canary_host.data, voidsafe_add(dev, u64(elems) * 4),
		u64(canary) * 4) == 0
	for v in canary_host {
		assert math.is_nan(v), 'canary word at end of GPU buffer was overwritten'
	}

	// Second sample fills max_samples=2.
	rt.observe_hidden(2, dev, false, rows, hidden, sp) or { panic(err) }
	assert rt.activation_capture_count() == 2
	first_copy := rt.capture.pos_acts[1].clone()
	// Third sample exceeds max_samples and must error without mutating state.
	if _ := rt.observe_hidden(2, dev, false, rows, hidden, sp) {
		assert false, 'capture overflow beyond max_samples must fail'
	}
	assert rt.activation_capture_count() == 2
	assert rt.capture.pos_acts[1] == first_copy
	// Canary still intact after failed overflow attempt.
	mut canary_host2 := []f32{len: canary}
	assert sp.dma_d2h_sync(canary_host2.data, voidsafe_add(dev, u64(elems) * 4),
		u64(canary) * 4) == 0
	for v in canary_host2 {
		assert math.is_nan(v)
	}

	// Reset lifecycle clears count; non-finite hidden fails closed and does not append.
	rt.reset_activation_capture()
	assert rt.activation_capture_count() == 0
	rt.begin_activation_capture(2, 1, 3) or { panic(err) }
	mut nan_data := data.clone()
	nan_data[1] = f32(math.nan())
	assert sp.dma_h2d_sync(dev, nan_data.data, u64(elems) * 4) == 0
	if _ := rt.observe_hidden(2, dev, false, rows, hidden, sp) {
		assert false, 'non-finite hidden values must be rejected'
	}
	assert rt.activation_capture_count() == 0
	assert rt.capture.pos_acts.len == 0
	// Capture works again after restoring finite data.
	assert sp.dma_h2d_sync(dev, data.data, u64(elems) * 4) == 0
	rt.observe_hidden(2, dev, false, rows, hidden, sp) or { panic(err) }
	assert rt.activation_capture_count() == 1
	// end_activation_capture disarms further observation.
	rt.end_activation_capture()
	rt.observe_hidden(2, dev, false, rows, hidden, sp) or { panic(err) }
	assert rt.activation_capture_count() == 1
}

fn test_gpu_activation_capture_f16_and_calibration_pipeline() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	rows := 2
	hidden := 4
	elems := rows * hidden
	canary := 3
	// ---- f16 capture path with poisoned canary beyond the captured region ----
	dev16 := cuda.malloc_device(u64(elems + canary) * 2) or { panic(err) }
	defer {
		cuda.free_device(dev16)
	}
	mut poison16 := []u16{len: elems + canary, init: u16(0x7e00)} // f16 NaN
	assert sp.dma_h2d_sync(dev16, poison16.data, u64(poison16.len) * 2) == 0
	mut h16 := []u16{len: elems}
	// Rows: [0.5, 1.0, 1.5, 2.0] and [1.5, 2.0, 2.5, 3.0]; mean = [1.0, 1.5, 2.0, 2.5].
	for r in 0 .. rows {
		for d in 0 .. hidden {
			val := f32(0.5 + f64(r) * 1.0 + f64(d) * 0.5)
			h16[r * hidden + d] = f32_to_f16_bits(val)
		}
	}
	assert sp.dma_h2d_sync(dev16, h16.data, u64(elems) * 2) == 0
	mut rt := SteeringRuntime{}
	rt.begin_activation_capture(4, 1, 2) or { panic(err) }
	rt.observe_hidden(4, dev16, true, rows, hidden, sp) or { panic(err) }
	assert rt.activation_capture_count() == 1
	expected_f16 := [f64(1.0), 1.5, 2.0, 2.5]
	for d in 0 .. hidden {
		assert math.abs(f64(rt.capture.pos_acts[0][d]) - expected_f16[d]) <= 1e-4
	}
	mut canary16 := []u16{len: canary}
	assert sp.dma_d2h_sync(canary16.data, voidsafe_add(dev16, u64(elems) * 2),
		u64(canary) * 2) == 0
	for v in canary16 {
		assert v == u16(0x7e00), 'f16 canary word was overwritten'
	}

	// ---- f32 GPU capture -> Fisher-LDA calibration ----
	dev32 := cuda.malloc_device(u64(2 * rows * hidden) * 4) or { panic(err) }
	defer {
		cuda.free_device(dev32)
	}
	mut pos_data := []f32{len: rows * hidden}
	for r in 0 .. rows {
		for d in 0 .. hidden {
			pos_data[r * hidden + d] = f32(d + 1)
		}
	}
	mut neg_data := []f32{len: rows * hidden}
	for r in 0 .. rows {
		for d in 0 .. hidden {
			neg_data[r * hidden + d] = f32(-(d + 1))
		}
	}
	// Both rows within a class are identical -> variance zero, so the Fisher-LDA
	// direction is normalize(mu_pos - mu_neg) = normalize([2,4,6,8]).
	assert sp.dma_h2d_sync(dev32, pos_data.data, u64(rows * hidden) * 4) == 0
	assert sp.dma_h2d_sync(voidsafe_add(dev32, u64(rows * hidden) * 4), neg_data.data,
		u64(rows * hidden) * 4) == 0
	rt.reset_activation_capture()
	rt.begin_activation_capture(2, 1, 2) or { panic(err) }
	rt.observe_hidden(2, dev32, false, rows, hidden, sp) or { panic(err) }
	rt.observe_hidden(2, dev32, false, rows, hidden, sp) or { panic(err) }
	assert rt.capture.pos_acts.len == 2
	rt.begin_activation_capture(2, 2, 2) or { panic(err) }
	rt.observe_hidden(2, voidsafe_add(dev32, u64(rows * hidden) * 4), false, rows, hidden,
		sp) or { panic(err) }
	rt.observe_hidden(2, voidsafe_add(dev32, u64(rows * hidden) * 4), false, rows, hidden,
		sp) or { panic(err) }
	assert rt.capture.neg_acts.len == 2
	assert rt.activation_capture_count() == 4
	ab := rt.calibrate_direction(2, f32(1e-3), 1.0, 0.0) or { panic(err) }
	norm := math.sqrt(4.0 + 16.0 + 36.0 + 64.0)
	expected_dir := [2.0 / norm, 4.0 / norm, 6.0 / norm, 8.0 / norm]
	assert ab.primary_dir.len == 4
	for d in 0 .. 4 {
		assert math.abs(f64(ab.primary_dir[d]) - expected_dir[d]) <= 2e-4
	}
	assert rt.abliteration.len == 1
	assert rt.enabled == true
	// Apply the calibrated direction on a real vector and confirm orthogonality.
	mut x := [f32(1.0), 2.0, 3.0, 4.0]
	assert (rt.apply_layer(2, mut x) or { panic(err) }) == 1
	mut dot := 0.0
	for d in 0 .. 4 {
		dot += f64(x[d]) * f64(ab.primary_dir[d])
	}
	assert math.abs(dot) <= 1e-4
}

fn voidsafe_add(p voidptr, off u64) voidptr {
	return unsafe { voidptr(u64(p) + off) }
}
