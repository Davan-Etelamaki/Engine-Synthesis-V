// Scope: Unit tests for Qwen4 runtime SKU dispatch planning, warmup guards, and step dispatch.
// Targets: ext_select_runtime_plan, ext_init_warmup, ext_step_dispatch.
// Invariants: sm_89/sm_87 never select sm_120 profiles; dry_run and non-CUDA warmup return empty plans;
//             non-CUDA ext_step_dispatch skips CUDA launches without fabricating a hardware profile.
module dispatch

import cuda

fn test_ext_runtime_plan_and_dispatch_guards() {
	plan_120 := ext_select_runtime_plan(12, 0, 170, 4096, 128)
	assert plan_120.sm_arch == 120
	assert plan_120.supports_pdl

	plan_89 := ext_select_runtime_plan(8, 9, 128, 4096, 128)
	assert plan_89.sm_arch == 89 && plan_89.sm_arch < 120
	assert !plan_89.supports_pdl

	plan_87 := ext_select_runtime_plan(8, 7, 16, 4096, 128)
	assert plan_87.sm_arch == 87 && plan_87.sm_arch < 120
	assert !plan_87.supports_pdl

	dry_ctx := DispatchCtx{
		dry_run: true
	}
	assert ext_init_warmup(&dry_ctx).sm_arch == 0

	$if !cuda ? {
		live_ctx := DispatchCtx{
			dry_run: false
		}
		assert ext_init_warmup(&live_ctx).sm_arch == 0
		ext_step_dispatch(&live_ctx, 1, 32, false, false) or {
			panic('ext_step_dispatch must skip cleanly when CUDA is disabled: ${err}')
		}
	}

	if _, _ := cuda.device_compute_capability(-1) {
		assert false, 'device_compute_capability(-1) must fail closed'
	}
	$if !cuda ? {
		if _, _ := cuda.device_compute_capability(0) {
			assert false, 'device_compute_capability(0) must fail closed when CUDA is disabled'
		}
	}
}
