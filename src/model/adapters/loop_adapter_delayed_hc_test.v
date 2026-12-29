module adapters

// Sequential-reference oracle for advance_delayed_hc_pass: exercises delayed GDN
// residual accumulation across a QSA mixer boundary, trailing GDN accumulation after
// the last boundary, and the pass-0 bit-exact passthrough contract.
fn oracle_advance_delayed_hc(initial [4][]f32, mixer CrossPassMixer, pass_idx int, kinds []HybridLayerKind) [4][]f32 {
	dim := initial[0].len
	mut streams := [4][]f32{}
	for s := 0; s < 4; s++ {
		streams[s] = initial[s].clone()
	}
	if pass_idx < 1 {
		return streams
	}
	mut hidden := initial[0].clone()
	mut pending := []f32{len: dim, init: f32(0.0)}
	for layer_idx, kind in kinds {
		if kind == .gdn_linear {
			src := streams[layer_idx % 4]
			for d := 0; d < dim; d++ {
				pending[d] += src[d]
			}
		} else {
			for d := 0; d < dim; d++ {
				hidden[d] += pending[d]
				pending[d] = 0.0
			}
			streams[0] = hidden.clone()
			mut next := [4][]f32{}
			for i := 0; i < 4; i++ {
				mut out := []f32{len: dim}
				for d := 0; d < dim; d++ {
					mut acc := f32(0.0)
					for j := 0; j < 4; j++ {
						acc += mixer.mix_weights[i][j] * streams[j][d]
					}
					out[d] = mixer.residual_alpha * acc + mixer.gate_bias[i]
				}
				next[i] = out
			}
			streams = next
			hidden = streams[0].clone()
		}
	}
	for d := 0; d < dim; d++ {
		hidden[d] += pending[d]
		pending[d] = 0.0
	}
	streams[0] = hidden.clone()
	return streams
}

fn make_loop_adapter_test_workspace(dim int) LoopAdapterRuntime {
	mut r := new_loop_adapter_runtime(2, 2, dim, 0.5)
	for s := 0; s < 4; s++ {
		mut data := []f32{len: dim}
		for d := 0; d < dim; d++ {
			data[d] = f32((s + 1) * 10 + d) * 0.125
		}
		r.workspace[s].data = data
	}
	// Non-identity doubly-stochastic mix so boundary mixing is observable.
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			r.mixer.mix_weights[i][j] = if i == j { f32(0.55) } else { f32(0.15) }
		}
	}
	r.mixer.gate_bias[0] = f32(0.01)
	r.mixer.gate_bias[1] = f32(-0.02)
	r.mixer.gate_bias[2] = f32(0.03)
	r.mixer.gate_bias[3] = f32(-0.04)
	r.mixer.residual_alpha = 1.0
	return r
}

fn test_loop_adapter_delayed_hc_commits_to_workspace_oracle() {
	dim := 8
	mut r := make_loop_adapter_test_workspace(dim)
	mut initial := [4][]f32{}
	for s := 0; s < 4; s++ {
		initial[s] = r.workspace[s].data.clone()
	}
	// Two QSA boundaries with leading GDN accumulation and trailing GDN after the last boundary.
	kinds := [HybridLayerKind.gdn_linear, HybridLayerKind.gdn_linear,
		HybridLayerKind.qsa_full_attn, HybridLayerKind.gdn_linear,
		HybridLayerKind.qsa_full_attn, HybridLayerKind.gdn_linear]
	r.advance_delayed_hc_pass(1, kinds) or {
		assert false, 'advance_delayed_hc_pass failed: ${err}'
		return
	}
	expected := oracle_advance_delayed_hc(initial, r.mixer, 1, kinds)
	for s := 0; s < 4; s++ {
		assert r.workspace[s].data.len == dim
		for d := 0; d < dim; d++ {
			diff := r.workspace[s].data[d] - expected[s][d]
			assert diff > -1e-5 && diff < 1e-5, 'stream ${s} dim ${d}: got ${r.workspace[s].data[d]} expected ${expected[s][d]}'
		}
	}
	// The delayed GDN residual must actually reach stream 0, not be dropped.
	mut stream0_changed := false
	for d := 0; d < dim; d++ {
		if r.workspace[0].data[d] != initial[0][d] {
			stream0_changed = true
		}
	}
	assert stream0_changed, 'delayed HC residual was not committed into stream 0'
}

fn test_loop_adapter_delayed_hc_pass0_passthrough() {
	dim := 8
	mut r := make_loop_adapter_test_workspace(dim)
	mut initial := [4][]f32{}
	for s := 0; s < 4; s++ {
		initial[s] = r.workspace[s].data.clone()
	}
	kinds := [HybridLayerKind.gdn_linear, HybridLayerKind.qsa_full_attn, HybridLayerKind.gdn_linear]
	r.advance_delayed_hc_pass(0, kinds) or {
		assert false, 'advance_delayed_hc_pass pass0 failed: ${err}'
		return
	}
	for s := 0; s < 4; s++ {
		for d := 0; d < dim; d++ {
			assert r.workspace[s].data[d] == initial[s][d], 'pass 0 must be bit-exact passthrough at stream ${s} dim ${d}'
		}
	}
}
