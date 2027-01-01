// CPU host KV loop-pass attention oracle parity tests.
//
// Scope & shapes:
//   - 64-dim heads, loop_passes in {2, 3, 4}, seq_len in {17, 129} (below and above the 64-token SWA window).
//   - Pass-0 global history holds tokens older than the SWA window; per-pass rings hold disjoint residue slices of the recent window.
//
// Targets:
//   - Production cpu_loop_pass_attention disjoint-partition merge vs naive FP64 softmax over the full token sequence.
//
// Invariants:
//   - Every token is attended exactly once across pass-0 global + per-pass rings (no duplicate LSE merge).
//   - Output vector and log-sum-exp match the independent naive FP64 attention oracle within 1e-5.
module cpu

import kv.gdn
import math

fn test_cpu_loop_pass_attention_oracle_parity() {
	head_dim := 64
	scale := 1.0 / math.sqrt(f64(head_dim))
	for passes in [2, 3, 4] {
		for seq_len in [17, 129] {
			mut pool := gdn.new_loop_swa_pool(passes, head_dim, 64) or {
				panic('new_loop_swa_pool failed: ${err}')
			}
			mut all_k := [][]f32{len: seq_len}
			mut all_v := [][]f32{len: seq_len}
			ring_slots := passes - 1
			for pos in 0 .. seq_len {
				mut k := []f32{len: head_dim}
				mut v := []f32{len: head_dim}
				for d in 0 .. head_dim {
					k[d] = f32(math.sin(f64(pos) * 0.37 + f64(d) * 0.11)
						+ 0.2 * math.cos(f64(pos + d) * 0.05))
					v[d] = f32(math.cos(f64(pos) * 0.23 - f64(d) * 0.07)
						+ 0.3 * math.sin(f64(pos * 3 + d) * 0.03))
				}
				all_k[pos] = k.clone()
				all_v[pos] = v.clone()
				pool.append_kv(0, pos, k, v) or { panic('append pass0 failed: ${err}') }
				for p in 1 .. passes {
					if (pos % ring_slots) == (p - 1) {
						pool.append_kv(p, pos, k, v) or { panic('append ring failed: ${err}') }
					}
				}
			}
			mut q := []f32{len: head_dim}
			for d in 0 .. head_dim {
				q[d] = f32(math.sin(f64(d) * 0.19 + 0.7) + 0.1 * math.cos(f64(d) * 0.41))
			}
			part := cpu_loop_pass_attention(q, &pool, passes, seq_len, 64, scale) or {
				panic('cpu_loop_pass_attention failed: ${err}')
			}
			mut scores := []f64{len: seq_len}
			mut max_s := -1e300
			for t in 0 .. seq_len {
				mut dot := f64(0.0)
				for d in 0 .. head_dim {
					dot += f64(q[d]) * f64(all_k[t][d])
				}
				s := dot * scale
				scores[t] = s
				if s > max_s {
					max_s = s
				}
			}
			mut sum_e := f64(0.0)
			mut out := []f64{len: head_dim}
			for t in 0 .. seq_len {
				w := math.exp(scores[t] - max_s)
				sum_e += w
				for d in 0 .. head_dim {
					out[d] += w * f64(all_v[t][d])
				}
			}
			lse_oracle := max_s + math.log(sum_e)
			mut max_abs := f64(0.0)
			for d in 0 .. head_dim {
				expected := out[d] / sum_e
				diff := math.abs(f64(part.out[d]) - expected)
				if diff > max_abs {
					max_abs = diff
				}
			}
			assert part.out.len == head_dim
			assert max_abs < 1e-5
			assert math.abs(part.lse - lse_oracle) < 1e-5
		}
	}
}

fn test_cpu_kv_options_and_chat_fail_closed() {
	opts := new_cpu_kv_options_from_cfg(CpuKvEnvConfig{})
	assert opts.loop_passes >= 0 && !opts.aqua
	if _ := run_cpu_chat_with_cfg('/nonexistent/esv_cpu_model_dir', '/nonexistent/w.safetensors',
		'hi', 2, '', CpuKvEnvConfig{}) {
		assert false, 'run_cpu_chat_with_cfg must fail closed on missing model dir'
	}
}

fn test_cpu_kv_telemetry_and_chat_summary() {
	empty_rt := CpuKvRuntime{}
	assert empty_rt.kv_telemetry_line() == ''

	rt_loop := CpuKvRuntime{
		loop_touched: 3
	}
	assert rt_loop.kv_telemetry_line() == 'loop_touched=3 sgf_stored=0 sgf_rehydrated=0 sgf_rerotated=0 sgf_offloaded=0'

	rt_stored := CpuKvRuntime{
		sgf_stored: 2
	}
	assert rt_stored.kv_telemetry_line() == 'loop_touched=0 sgf_stored=2 sgf_rehydrated=0 sgf_rerotated=0 sgf_offloaded=0'

	rt_rehyd := CpuKvRuntime{
		sgf_rehydrated: 4
	}
	assert rt_rehyd.kv_telemetry_line() == 'loop_touched=0 sgf_stored=0 sgf_rehydrated=4 sgf_rerotated=0 sgf_offloaded=0'

	rt_rerot := CpuKvRuntime{
		sgf_rerotated: 5
	}
	assert rt_rerot.kv_telemetry_line() == 'loop_touched=0 sgf_stored=0 sgf_rehydrated=0 sgf_rerotated=5 sgf_offloaded=0'

	rt_off := CpuKvRuntime{
		sgf_offloaded: 6
	}
	assert rt_off.kv_telemetry_line() == 'loop_touched=0 sgf_stored=0 sgf_rehydrated=0 sgf_rerotated=0 sgf_offloaded=6'

	res_zero := CpuGenResult{}
	assert format_cpu_chat_summary(res_zero, false) == 'ENGINE_SYNTHESIS_CPU_CHAT tokens=0 hit_eos=false ms=0 tok_s=0.00 patched=false'

	res_kv := CpuGenResult{
		tokens:       [1, 2]
		hit_eos:      true
		ms:           1000
		kv_telemetry: rt_loop.kv_telemetry_line()
	}
	assert format_cpu_chat_summary(res_kv, true) == 'ENGINE_SYNTHESIS_CPU_CHAT tokens=2 hit_eos=true ms=1000 tok_s=2.00 patched=true loop_touched=3 sgf_stored=0 sgf_rehydrated=0 sgf_rerotated=0 sgf_offloaded=0'
}
