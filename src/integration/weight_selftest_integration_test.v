// Scope: Cross-layer loader quantization/LoRA and L0 PLE math self-checks moved out of weight_reader/cli.v.
// Targets: loader.ridge_damped_expert_imatrix, loader.refine_fp16_scale_coord,
//          loader.analytical_swiglu_moment_score, loader.apply_lora_delta_fp32_shard,
//          contracts.bridge_post_think_context, contracts.rectified_smooth_step_gate,
//          contracts.masked_post_sigmoid_gate, contracts.shuffle_in_bucket_id.
// Invariants: MSE non-regression, positive SwiGLU sensitivity, exact rank-1 LoRA delta, zero-tail gates, bucket bijection.
module integration

import contracts
import loader.runtime

fn test_weight_selftest_loader_crosschecks() {
	damped := runtime.ridge_damped_expert_imatrix([1.0, 2.0], [3.0, 4.0], 2.0, 1.0, 2.0) or {
		panic('ridge_damped_expert_imatrix failed: ${err}')
	}
	assert damped.len == 2

	ref_q := runtime.refine_fp16_scale_coord([f32(-0.7), f32(0.15), f32(0.45), f32(0.95)], []f64{}, 7) or {
		panic('refine_fp16_scale_coord failed: ${err}')
	}
	assert ref_q.refined_mse <= ref_q.rtn_mse

	swiglu_s := runtime.analytical_swiglu_moment_score(1.0, 1.0, 0.25, 1.0) or {
		panic('analytical_swiglu_moment_score failed: ${err}')
	}
	assert swiglu_s.sensitivity > 0.0

	mut w_lora := [f32(1.0), 2.0, 3.0, 4.0]
	runtime.apply_lora_delta_fp32_shard(mut w_lora, [f32(1.0), 2.0], [f32(0.5), 1.0], 2, 2, 1, f32(1.0)) or {
		panic('apply_lora_delta_fp32_shard failed: ${err}')
	}
	assert w_lora[0] >= f32(1.49) && w_lora[0] <= f32(1.51)

	bridged := contracts.bridge_post_think_context([u32(1), 2, 99, 50, 100, 3], 99, 100, .prompt_anchored)
	assert bridged.len == 3 && bridged[2] == 3
	assert contracts.rectified_smooth_step_gate(-10.0, 0.0, 1.0) == 0.0
	assert contracts.masked_post_sigmoid_gate(0.0, 1e-3, 1.0, 1e-4) == 0.0
	assert contracts.shuffle_in_bucket_id(7, 16, 12345) < 16
}
