// Unit tests for ImageAdvancedParams parsing and apply_image_advanced_params
// propagation of t2i_adapters, ip_adapters, cache_thresh, cache_order, and
// cache_interval into core.ImageGenRequest with fail-closed bounds checks.
module image_routes

import diffusion.core
import diffusion.engine
import math
import server.image_agent
import server.infra
import sync.stdatomic
import time

fn test_apply_image_advanced_params_propagates_all_five_fields() {
	mut irh := new_image_routes_handler(ImageWatchdogOptions{}, image_agent.AgentSkillsConfig{})
	m := infra.decode_json_object('{"model":"sdxl_base","prompt":"test","width":64,"height":64,"steps":4,"cache_mode":"taylorseer","cache_thresh":0.22,"cache_order":3,"cache_interval":4,"t2i_adapters":[{"name":"depth_t2i","path":"depth_t2i.safetensors","scale":0.75}],"ip_adapters":[{"name":"ip_plus","path":"ip_plus.safetensors","scale":0.55}]}') or {
		panic('json decode failed: ${err}')
	}
	req := parse_openai_image_gen_request_with_state(mut irh, m, 'application/json') or {
		panic('parse_openai_image_gen_request_with_state failed: ${err}')
	}
	assert req.t2i_adapters.len == 1
	assert req.t2i_adapters[0].name == 'depth_t2i'
	assert math.abs(f64(req.t2i_adapters[0].scale) - 0.75) < 1e-5
	assert req.ip_adapters.len == 1
	assert req.ip_adapters[0].name == 'ip_plus'
	assert math.abs(f64(req.ip_adapters[0].scale) - 0.55) < 1e-5
	assert req.cache_mode == .taylorseer
	assert math.abs(f64(req.cache_thresh) - 0.22) < 1e-5
	assert req.cache_order == 3
	assert req.cache_interval == 4

	plan := engine.build_workflow_plan(req, .sdxl) or {
		panic('build_workflow_plan failed: ${err}')
	}
	assert plan.t2i_adapters.len == 1 && plan.t2i_adapters[0].name == 'depth_t2i'
	assert plan.ip_adapters.len == 1 && plan.ip_adapters[0].name == 'ip_plus'
	assert math.abs(f64(plan.cache_thresh) - 0.22) < 1e-5
	assert plan.cache_order == 3
	assert plan.cache_interval == 4
}

fn test_apply_image_advanced_params_rejects_out_of_bounds_cache_and_multi_adapters() {
	bad_payloads := [
		'{"model":"sdxl_base","prompt":"x","width":64,"height":64,"steps":2,"cache_thresh":-0.1}',
		'{"model":"sdxl_base","prompt":"x","width":64,"height":64,"steps":2,"cache_thresh":2.5}',
		'{"model":"sdxl_base","prompt":"x","width":64,"height":64,"steps":2,"cache_order":5}',
		'{"model":"sdxl_base","prompt":"x","width":64,"height":64,"steps":2,"cache_order":-1}',
		'{"model":"sdxl_base","prompt":"x","width":64,"height":64,"steps":2,"cache_interval":51}',
		'{"model":"sdxl_base","prompt":"x","width":64,"height":64,"steps":2,"cache_interval":-1}',
		'{"model":"sdxl_base","prompt":"x","width":64,"height":64,"steps":2,"t2i_adapters":[{"name":"a"},{"name":"b"}]}',
		'{"model":"sdxl_base","prompt":"x","width":64,"height":64,"steps":2,"ip_adapters":[{"name":"a"},{"name":"b"}]}',
	]
	mut irh := new_image_routes_handler(ImageWatchdogOptions{}, image_agent.AgentSkillsConfig{})
	for body in bad_payloads {
		m := infra.decode_json_object(body) or { panic('decode failed: ${err}') }
		mut rejected := false
		_ = parse_openai_image_gen_request_with_state(mut irh, m, 'application/json') or {
			rejected = true
			core.ImageGenRequest{}
		}
		assert rejected, 'expected rejection for ${body}'
	}
}

fn test_image_gen_interrupt_flag_clear_and_deadline_expiry() {
	mut irh := new_image_routes_handler(ImageWatchdogOptions{}, image_agent.AgentSkillsConfig{})
	assert !is_image_gen_interrupted(mut irh)
	epoch0 := get_image_interrupt_epoch(mut irh)
	request_image_gen_interrupt(mut irh)
	assert get_image_interrupt_epoch(mut irh) == epoch0 + 1
	assert is_image_gen_interrupted(mut irh)
	clear_image_gen_interrupt(mut irh)
	assert !is_image_gen_interrupted(mut irh)

	// begin_image_gen_watchdog must clear stale interrupt state immediately.
	request_image_gen_interrupt(mut irh)
	assert is_image_gen_interrupted(mut irh)
	begin_image_gen_watchdog(mut irh, 1000)
	assert !is_image_gen_interrupted(mut irh)

	// end_image_gen_watchdog must detect an expired deadline directly without
	// requiring is_image_gen_interrupted to run first.
	stdatomic.store_i64(&irh.image_ext.deadline_mono_ns, time.sys_mono_now() - 1)
	did_timeout_direct, did_cancel_direct := end_image_gen_watchdog(mut irh, false, '')
	assert did_timeout_direct
	assert !did_cancel_direct
	assert !is_image_gen_interrupted(mut irh)

	// is_image_gen_interrupted must also trip on expired deadline and clear cleanly.
	begin_image_gen_watchdog(mut irh, 1000)
	stdatomic.store_i64(&irh.image_ext.deadline_mono_ns, time.sys_mono_now() - 1)
	assert is_image_gen_interrupted(mut irh)
	did_timeout, did_cancel := end_image_gen_watchdog(mut irh, false, '')
	assert did_timeout
	assert !did_cancel
	assert !is_image_gen_interrupted(mut irh)

	// Cooperative cancel path clears interrupt and reports did_cancel only.
	begin_image_gen_watchdog(mut irh, 1000)
	request_image_gen_interrupt(mut irh)
	did_timeout_c, did_cancel_c := end_image_gen_watchdog(mut irh, true, 'cancelled')
	assert did_cancel_c
	assert !did_timeout_c
	assert !is_image_gen_interrupted(mut irh)
}
