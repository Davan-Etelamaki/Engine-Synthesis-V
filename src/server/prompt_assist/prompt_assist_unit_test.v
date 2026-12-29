// Scope: Pure zero-upward-import unit tests for prompt_assist identifier sanitization,
//        CSS color validation, blend mode normalization, and truncated JSON repair.
// Targets: sanitize_prompt_assist_ref_name, normalize_prompt_assist_source_id,
//          validate_prompt_assist_css_color, normalize_prompt_assist_blend_mode,
//          repair_truncated_llm_json_object.
// Invariants: unsafe chars are stripped and names capped at 48 bytes, invalid colors
//             fail closed to empty string, unknown blend modes coerce to normal, and
//             truncated plan JSON repairs only viable plans via LIFO bracket closing.
module prompt_assist

import json2
import net.http
import time

fn test_prompt_assist_ref_and_source_normalization() {
	assert sanitize_prompt_assist_ref_name('  hero_ref-01!@#  ') == 'hero_ref-01'
	assert sanitize_prompt_assist_ref_name('   ') == ''
	long_name := 'a'.repeat(prompt_assist_max_ref_name_len + 12)
	assert sanitize_prompt_assist_ref_name(long_name).len == prompt_assist_max_ref_name_len

	assert normalize_prompt_assist_source_id('  ORIGINAL ') == 'original'
	assert normalize_prompt_assist_source_id('Latest') == 'latest'
	assert normalize_prompt_assist_source_id(' layer/bg:1 ') == 'layerbg1'
}

fn test_prompt_assist_css_color_and_blend_mode_validation() {
	assert validate_prompt_assist_css_color(' #AbC ') == '#abc'
	assert validate_prompt_assist_css_color('#11223344') == '#11223344'
	assert validate_prompt_assist_css_color('transparent') == 'transparent'
	assert validate_prompt_assist_css_color('none') == 'none'
	assert validate_prompt_assist_css_color('rgba(10, 20, 30, 0.5)') == 'rgba(10, 20, 30, 0.5)'
	assert validate_prompt_assist_css_color('#12345') == ''
	assert validate_prompt_assist_css_color('#zzzzzz') == ''
	assert validate_prompt_assist_css_color('url(http://evil.invalid/x)') == ''
	assert validate_prompt_assist_css_color('red') == ''

	assert normalize_prompt_assist_blend_mode('  Soft_Light ') == 'soft-light'
	assert normalize_prompt_assist_blend_mode('MULTIPLY') == 'multiply'
	assert normalize_prompt_assist_blend_mode('') == 'normal'
	assert normalize_prompt_assist_blend_mode('bogus-mode') == 'normal'
}

fn test_prompt_assist_repair_truncated_llm_json_object() {
	// Complete JSON objects are not treated as truncated.
	assert repair_truncated_llm_json_object('{"prompt":"done"}') == none
	// Non-object or empty inputs return none.
	assert repair_truncated_llm_json_object('not json') == none
	assert repair_truncated_llm_json_object('') == none
	// Truncated inside an open string closes the quote and LIFO brace cleanly.
	raw_open_str := '{"prompt":"crisp golden studio port'
	repaired_str := repair_truncated_llm_json_object(raw_open_str) or {
		assert false, 'expected truncated open-string viable plan JSON to repair'
		return
	}
	decoded_str := (json2.decode[json2.Any](repaired_str) or {
		assert false, 'repaired open-string JSON must decode cleanly: ${err}'
		return
	}).as_map()
	assert (decoded_str['prompt'] or { json2.Any('') }).str() == 'crisp golden studio port'

	// Truncated after a comma rolls back to the last complete field with LIFO closers.
	raw_cut := '{"prompt":"crisp golden studio portrait","regions":[{"label":"subject","x1":0.1'
	repaired_cut := repair_truncated_llm_json_object(raw_cut) or {
		assert false, 'expected truncated nested viable plan JSON to repair'
		return
	}
	decoded_cut := (json2.decode[json2.Any](repaired_cut) or {
		assert false, 'repaired cut JSON must decode cleanly: ${err}'
		return
	}).as_map()
	assert (decoded_cut['prompt'] or { json2.Any('') }).str() == 'crisp golden studio portrait'

	// Truncated object with trailing comma and no viable plan keys returns none.
	assert repair_truncated_llm_json_object('{"notes":"only notes","extra":1,') == none
}

fn test_prompt_assist_state_config_routes_and_dial() {
	// validate_prompt_assist_api_key trims valid keys and rejects control chars.
	assert (validate_prompt_assist_api_key('  sk-abc123  ') or { panic(err) }) == 'sk-abc123'
	if _ := validate_prompt_assist_api_key('bad\r\nkey') {
		assert false, 'control chars in API key must fail'
	}

	// prompt_assist_arch_guidance distinguishes sd15, sdxl, and natural prose arches.
	assert prompt_assist_arch_guidance('sd15').contains('comma-separated')
	assert prompt_assist_arch_guidance('sdxl').contains('balanced natural')
	assert prompt_assist_arch_guidance('flux').contains('photographic prose')

	// new_prompt_assist_state + read_prompt_assist_config + status/assist HTTP routes.
	mut st := new_prompt_assist_state()
	u0, m0, k0, a0 := read_prompt_assist_config(mut st)
	assert u0 == '' && m0 == '' && k0 == '' && a0 == ''

	get_status := st.handle_image_prompt_assist_status(http.Request{ method: .get })
	assert get_status.status_code == 200 && get_status.body.contains('"configured":false')
	bad_status := st.handle_image_prompt_assist_status(http.Request{ method: .post })
	assert bad_status.status_code == 405

	unconf := st.handle_image_prompt_assist(http.Request{ method: .post, data: '{"action":"enhance"}' })
	assert unconf.status_code == 503 && unconf.body.contains('prompt_assist_unconfigured')
	bad_method := st.handle_image_prompt_assist(http.Request{ method: .get })
	assert bad_method.status_code == 405

	// resolve_prompt_assist_model_context_with_state surfaces requested model/arch without engine.
	mctx := resolve_prompt_assist_model_context_with_state(st, 'demo-xl.safetensors', 'sdxl', true, []string{}, []string{})
	assert mctx.model_name == 'demo-xl.safetensors' && mctx.arch == 'sdxl'

	// dial_tcp_with_timeout fails closed on invalid address.
	if _ := dial_tcp_with_timeout('invalid-no-port', 50 * time.millisecond) {
		assert false, 'invalid addr must fail dial_tcp_with_timeout'
	}
}
