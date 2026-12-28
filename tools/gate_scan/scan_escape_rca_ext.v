module main

import os

fn rca_add_ext_preload_entries(mut m map[string]u8) {
	c_files := [
		'src/server/image_api_ext.v',
		'src/diffusion/engine_assets.v',
		'src/diffusion/engine.v',
		'src/diffusion/unet_upsample_align.v',
		'src/diffusion/gpu_unet_fast.v',
		'src/diffusion/gpu_unet_sd.v',
		'src/diffusion/unet_sd.v',
		'web/admin.js',
		'src/server/image_prompt_assist_layers.v',
		'src/diffusion/gpu_pipeline_multi.v',
		'src/diffusion/gpu_pipeline_multi_ext.v',
		'src/diffusion/gpu_te_clip_t5.v',
		'src/diffusion/preproc_openpose_seg.v',
		'src/diffusion/preproc_runtime.v',
		'src/diffusion/gpu_pipeline_ref_images.v',
		'src/server/image_prompt_assist.v',
		'src/server/image_prompt_assist_plan.v',
		'src/diffusion/preproc_neural.v',
		'src/diffusion/engine_wiring.v',
		'src/server/image_catalog_snapshot.v',
		'src/server/image_prompt_assist_ops.v',
		'src/server/router_dispatch.v',
		'src/server/image_agent_session.v',
		'src/diffusion/exl3_linear.v',
		'src/diffusion/gpu_runner.v',
		'src/cognition/stream_parser.v',
	]
	for f in c_files {
		m[f] = m[f] | rca_mode_c
	}
	m['web/admin.html'] = m['web/admin.html'] | rca_mode_html
	m['src/diffusion/gpu_pipeline_multi_helpers.v'] = m['src/diffusion/gpu_pipeline_multi_helpers.v'] | rca_mode_lines
	m['scripts/fast_verify.sh'] = m['scripts/fast_verify.sh'] | rca_mode_hash
	m['AGENTS.md'] = m['AGENTS.md'] | rca_mode_raw
	m['.agents/rules/orchestrator-review.md'] = m['.agents/rules/orchestrator-review.md'] | rca_mode_raw
	m['scripts/promote_prod.sh'] = m['scripts/promote_prod.sh'] | rca_mode_raw
	m['src/diffusion/image_ops_schema.v'] = m['src/diffusion/image_ops_schema.v'] | rca_mode_raw
}

fn rca_count_stride_px(text string, val string) int {
	mut cnt := 0
	for line in text.split('\n') {
		mut pos := 0
		mut matched := false
		for pos < line.len {
			idx := line.index_after_('stride_px:', pos)
			if idx < 0 {
				break
			}
			mut k := idx + 'stride_px:'.len
			for k < line.len && rca_is_ws(line[k]) {
				k++
			}
			if rca_starts_at(line, k, val) {
				end := k + val.len
				if end >= line.len || !is_digit(line[end]) {
					matched = true
					break
				}
			}
			pos = idx + 1
		}
		if matched {
			cnt++
		}
	}
	return cnt
}

fn rca_has_js_stride64_ternary(js string) bool {
	mut pos := 0
	for pos < js.len {
		idx := js.index_after_('(isSd15', pos)
		if idx < 0 {
			return false
		}
		mut k := idx + '(isSd15'.len
		for k < js.len && rca_is_ws(js[k]) {
			k++
		}
		if rca_starts_at(js, k, '||') {
			k += 2
			for k < js.len && rca_is_ws(js[k]) {
				k++
			}
			if rca_starts_at(js, k, 'isSdxl)') {
				k += 'isSdxl)'.len
				for k < js.len && rca_is_ws(js[k]) {
					k++
				}
				if k < js.len && js[k] == `?` {
					k++
					for k < js.len && rca_is_ws(js[k]) {
						k++
					}
					if rca_starts_at(js, k, '64') {
						k += 2
						for k < js.len && rca_is_ws(js[k]) {
							k++
						}
						if k < js.len && js[k] == `:` {
							k++
							for k < js.len && rca_is_ws(js[k]) {
								k++
							}
							if rca_starts_at(js, k, '16') {
								return true
							}
						}
					}
				}
			}
		}
		pos = idx + 1
	}
	return false
}

// Gate L: stride64_upsample_align
fn rca_ext_check_l(mut cache RcaRepoCache) bool {
	req := ['src/server/image_api_ext.v', 'web/admin.js', 'src/diffusion/engine_assets.v',
		'src/diffusion/engine.v', 'src/diffusion/unet_upsample_align.v',
		'src/diffusion/gpu_unet_fast.v', 'src/diffusion/gpu_unet_sd.v', 'src/diffusion/unet_sd.v']
	for r in req {
		if !cache.has_file(r) {
			eprintln('FAIL [stride64_upsample_align] missing ${cache.root}/${r}')
			return false
		}
	}
	mut failed := false
	api_c := cache.get_c('src/server/image_api_ext.v') or { '' }
	if rca_count_stride_px(api_c, '8') > 0 {
		eprintln('FAIL [stride64_upsample_align] image_api_ext.v contains forbidden stride_px: 8')
		failed = true
	}
	for arch in ['sd15', 'sdxl'] {
		if arm := rca_extract_arm(api_c, arch) {
			cnt := rca_count_stride_px(arm, '64')
			if cnt < 2 {
				eprintln("FAIL [stride64_upsample_align] image_api_ext.v '${arch}' arm must set stride_px: 64 (>=2 presets, got ${cnt})")
				failed = true
			}
		} else {
			eprintln('FAIL [stride64_upsample_align] escape_rca_scan extract-arm failed')
			failed = true
		}
	}
	js_c := cache.get_c('web/admin.js') or { '' }
	if !rca_has_js_stride64_ternary(js_c) {
		eprintln('FAIL [stride64_upsample_align] web/admin.js fallback stride_px must be 64 for sd15/sdxl')
		failed = true
	}
	ea_c := cache.get_c('src/diffusion/engine_assets.v') or { '' }
	for f in ['arch_pixel_stride', 'snap_dim_to_stride', 'resolve_edit_target_dims_for_arch'] {
		if !rca_has_word(ea_c, f) {
			eprintln('FAIL [stride64_upsample_align] engine_assets.v missing ${f}')
			failed = true
		}
	}
	eng_c := cache.get_c('src/diffusion/engine.v') or { '' }
	eng_edit_c := cache.get_c('src/diffusion/engine_edit_helpers.v') or { '' }
	if !rca_has_word(eng_c, 'resolve_edit_plan_and_dims')
		&& !rca_has_word(eng_edit_c, 'resolve_edit_plan_and_dims') {
		eprintln('FAIL [stride64_upsample_align] engine.v / engine_edit_helpers.v missing resolve_edit_plan_and_dims')
		failed = true
	}
	for f in ['gpu_unet_fast.v', 'gpu_unet_sd.v', 'unet_sd.v'] {
		c := cache.get_c('src/diffusion/${f}') or { '' }
		if !c.contains('maybe_crop_upsample_') {
			eprintln('FAIL [stride64_upsample_align] ${f} missing maybe_crop_upsample_ call')
			failed = true
		}
	}
	if failed {
		return false
	}
	println('PASS [stride64_upsample_align]')
	return true
}

fn rca_has_kv_literal(text string, key string, val string) bool {
	mut pos := 0
	for pos < text.len {
		idx := text.index_after_(key, pos)
		if idx < 0 {
			return false
		}
		mut k := idx + key.len
		for k < text.len && rca_is_ws(text[k]) {
			k++
		}
		if rca_starts_at(text, k, val) {
			return true
		}
		pos = idx + 1
	}
	return false
}

// Gate M: ui_hydration_clear_mask_and_svg_sanitizer
fn rca_ext_check_m(mut cache RcaRepoCache) bool {
	for r in ['web/admin.html', 'web/admin.js', 'src/server/image_prompt_assist_layers.v'] {
		if !cache.has_file(r) {
			eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] missing ${cache.root}/${r}')
			return false
		}
	}
	mut failed := false
	hc := cache.get_html('web/admin.html') or { '' }
	for tok in ['img_ai_edit_clear_btn', 'img_ai_edit_restore_orig_btn', 'img_layer_modal',
		'img_ref_preview_modal'] {
		if !hc.contains('id="${tok}"') {
			eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.html missing id="${tok}"')
			failed = true
		}
	}
	jc := cache.get_c('web/admin.js') or { '' }
	if fn_body := rca_extract_fn(jc, 'imgStudioLoadCatalogs', true) {
		if !fn_body.contains('active_model') || !fn_body.contains('m.loaded') {
			eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] imgStudioLoadCatalogs must hydrate active_model and m.loaded')
			failed = true
		}
	} else {
		eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] escape_rca_scan extract-fn failed')
		failed = true
	}
	if fn_body := rca_extract_fn(jc, 'imgStudioClearAiEdits', true) {
		if !fn_body.contains('aiGenerated') || !fn_body.contains('auto_planned')
			|| !fn_body.to_lower().contains('mask') {
			eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] imgStudioClearAiEdits must clear mask, aiGenerated layers, and auto_planned CNs')
			failed = true
		}
	} else {
		eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] escape_rca_scan extract-fn failed')
		failed = true
	}
	if !jc.contains('mask_b64 =') {
		eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.js missing mask_b64 export')
		failed = true
	}
	if !rca_has_js_fn_decl(jc, 'imgStudioDrawRefMaskOverlay') {
		eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.js missing imgStudioDrawRefMaskOverlay')
		failed = true
	}
	if !jc.contains('op.adjust') {
		eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.js missing op.adjust signed delta handling')
		failed = true
	}
	if !rca_has_js_fn_decl(jc, 'imgStudioAutoCutoutBgCanvas') {
		eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.js missing imgStudioAutoCutoutBgCanvas')
		failed = true
	}
	if !rca_has_kv_literal(jc, 'invert:', 'false') {
		eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.js missing invert: false on planMaskShapes')
		failed = true
	}
	if !jc.contains('sh.x1') {
		eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] web/admin.js missing sh.x1 for vector text shapes')
		failed = true
	}
	lc := cache.get_c('src/server/image_prompt_assist_layers.v') or { '' }
	svg_tokens := ['<script', '<foreignobject', '<animate', '<set', '<image', '&#', 'data:',
		'<?', 'javascript:', 'http://']
	if fn_body := rca_extract_fn(lc, 'sanitize_prompt_assist_svg', false) {
		for tok in svg_tokens {
			if !fn_body.contains("'${tok}'") {
				eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] sanitize_prompt_assist_svg missing token ${tok}')
				failed = true
			}
		}
		if !fn_body.contains("'url('") {
			if !rca_has_word(fn_body, 'svg_has_external_url')
				|| !rca_has_fn_decl(lc, 'svg_has_external_url') {
				eprintln("FAIL [ui_hydration_clear_mask_and_svg_sanitizer] sanitize_prompt_assist_svg missing 'url(' check or svg_has_external_url helper")
				failed = true
			}
		}
	} else {
		eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] escape_rca_scan extract-fn failed')
		failed = true
	}
	mut svg_list := rca_const_list(jc, 'IMG_STUDIO_SVG_FORBIDDEN_SUBSTRINGS', '];')
	if fn_body := rca_extract_fn(jc, 'imgStudioSanitizeSvg', true) {
		svg_list += '\n' + fn_body
	} else {
		eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] escape_rca_scan extract-fn failed')
		failed = true
	}
	for tok in ['<script', '<foreignobject', '<animate', '<set', '<image', '&#', 'data:', '<?',
		'javascript:', 'http://', 'url('] {
		if !svg_list.contains(tok) {
			eprintln('FAIL [ui_hydration_clear_mask_and_svg_sanitizer] imgStudioSanitizeSvg missing token ${tok}')
			failed = true
		}
	}
	if failed {
		return false
	}
	println('PASS [ui_hydration_clear_mask_and_svg_sanitizer]')
	return true
}

fn rca_has_use_penult_clip_skip_or(text string) bool {
	for line in text.split('\n') {
		ui := line.index('use_penult') or { continue }
		rest := line[ui + 10..]
		mut pos := 0
		for pos < rest.len {
			oi := rest.index_after_('||', pos)
			if oi < 0 {
				break
			}
			mut k := oi + 2
			for k < rest.len && rca_is_ws(rest[k]) {
				k++
			}
			if rca_starts_at(rest, k, 'plan.') {
				k += 5
			}
			if rca_starts_at(rest, k, 'clip_skip') {
				k += 9
				for k < rest.len && rca_is_ws(rest[k]) {
					k++
				}
				if rca_starts_at(rest, k, '>=') {
					k += 2
					for k < rest.len && rca_is_ws(rest[k]) {
						k++
					}
					if k < rest.len && rest[k] == `2` {
						return true
					}
				}
			}
			pos = oi + 2
		}
	}
	return false
}

// Gate N: sd15_clip_skip_openpose_seg_and_ref_helpers
fn rca_ext_check_n(mut cache RcaRepoCache) bool {
	req := ['src/diffusion/gpu_pipeline_multi.v', 'src/diffusion/gpu_pipeline_multi_ext.v',
		'src/diffusion/gpu_te_clip_t5.v', 'src/diffusion/preproc_openpose_seg.v',
		'src/diffusion/preproc_runtime.v', 'src/diffusion/gpu_pipeline_ref_images.v',
		'src/diffusion/gpu_pipeline_multi_helpers.v']
	for r in req {
		if !cache.has_file(r) {
			eprintln('FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] missing ${cache.root}/${r}')
			return false
		}
	}
	mut failed := false
	for rel in ['src/diffusion/gpu_pipeline_multi.v', 'src/diffusion/gpu_pipeline_multi_ext.v'] {
		c := cache.get_c(rel) or { '' }
		if rca_has_use_penult_clip_skip_or(c) {
			eprintln('FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] ${os.base(rel)} must not OR clip_skip >= 2 into use_penult')
			failed = true
		}
	}
	clip_c := cache.get_c('src/diffusion/gpu_te_clip_t5.v') or { '' }
	if !rca_capture_layer_ok(clip_c) {
		eprintln('FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] gpu_te_clip_t5.v must apply diff_layernorm_bf16 when capture_layer && !use_penultimate')
		failed = true
	}
	opseg_c := cache.get_c('src/diffusion/preproc_openpose_seg.v') or { '' }
	if !opseg_c.contains('[up[3], up[2], up[1], up[0]]') {
		eprintln('FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] preproc_openpose_seg.v missing reversed [up[3], up[2], up[1], up[0]] concat')
		failed = true
	}
	prt_c := cache.get_c('src/diffusion/preproc_runtime.v') or { '' }
	if fn_body := rca_extract_fn(prt_c, 'ready_neural_preprocessors', false) {
		if !fn_body.contains("'openpose'") || !fn_body.contains("'seg'") {
			eprintln('FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] ready_neural_preprocessors() must check openpose and seg')
			failed = true
		}
	} else {
		eprintln('FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] escape_rca_scan extract-fn failed')
		failed = true
	}
	refs_c := cache.get_c('src/diffusion/gpu_pipeline_ref_images.v') or { '' }
	for f in ['blend_reference_latents_f32', 'decode_resize_ref_rgb', 'validate_reference_images_b64'] {
		if !rca_has_fn_decl(refs_c, f) {
			eprintln('FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] gpu_pipeline_ref_images.v missing fn ${f}()')
			failed = true
		}
	}
	lines := cache.get_lines('src/diffusion/gpu_pipeline_multi_helpers.v')
	if lines < 1000 {
		eprintln('FAIL [sd15_clip_skip_openpose_seg_and_ref_helpers] gpu_pipeline_multi_helpers.v truncated (${lines} < 1000 LOC)')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [sd15_clip_skip_openpose_seg_and_ref_helpers]')
	return true
}

fn rca_has_minified_hint(s string) bool {
	low := s.to_lower()
	return low.contains('minified') || low.contains('single-line') || low.contains('single line')
}

// Gate O: truncated_json_repair_and_compact_retry
fn rca_ext_check_o(mut cache RcaRepoCache) bool {
	req := ['src/server/image_prompt_assist_layers.v', 'src/server/image_prompt_assist.v',
		'src/server/image_prompt_assist_plan.v', 'AGENTS.md']
	for r in req {
		if !cache.has_file(r) {
			eprintln('FAIL [truncated_json_repair_and_compact_retry] missing ${cache.root}/${r}')
			return false
		}
	}
	mut failed := false
	lc := cache.get_c('src/server/image_prompt_assist_layers.v') or { '' }
	if !rca_has_fn_decl(lc, 'repair_truncated_llm_json_object') {
		eprintln('FAIL [truncated_json_repair_and_compact_retry] image_prompt_assist_layers.v missing fn repair_truncated_llm_json_object()')
		failed = true
	}
	sc := cache.get_c('src/server/image_prompt_assist.v') or { '' }
	if rca_has_call(sc, 'repair_truncated_llm_json_object') {
		// ok
	} else if rca_has_call(sc, 'try_repair_prompt_assist_responses') {
		wrap_fn := rca_extract_fn(lc, 'try_repair_prompt_assist_responses', false) or { '' }
		if wrap_fn.len == 0 || !rca_has_call(wrap_fn, 'repair_truncated_llm_json_object') {
			eprintln('FAIL [truncated_json_repair_and_compact_retry] try_repair_prompt_assist_responses() must exist in layers.v and call repair_truncated_llm_json_object()')
			failed = true
		}
	} else {
		eprintln('FAIL [truncated_json_repair_and_compact_retry] image_prompt_assist.v must invoke repair_truncated_llm_json_object() or try_repair_prompt_assist_responses()')
		failed = true
	}
	pc := cache.get_c('src/server/image_prompt_assist_plan.v') or { '' }
	mut retry_blk := rca_window_literal(sc, 'strict_retry', 20)
	if retry_blk.len == 0 || !rca_has_minified_hint(retry_blk) {
		retry_blk = rca_window_rev_retry(pc, 10)
	}
	if retry_blk.len == 0 || !rca_has_minified_hint(retry_blk) {
		eprintln('FAIL [truncated_json_repair_and_compact_retry] strict_retry (in image_prompt_assist.v or image_prompt_assist_plan.v) must instruct minified single-line JSON')
		failed = true
	}
	if rules_fn := rca_extract_fn(pc, 'prompt_assist_edit_rules', false) {
		if !rca_has_minified_hint(rules_fn) {
			eprintln('FAIL [truncated_json_repair_and_compact_retry] image_prompt_assist_plan.v must require minified single-line JSON')
			failed = true
		}
	} else {
		eprintln('FAIL [truncated_json_repair_and_compact_retry] prompt_assist_edit_rules() missing in image_prompt_assist_plan.v')
		failed = true
	}
	if norm_fn := rca_extract_fn(pc, 'normalize_plan_edit', false) {
		if !norm_fn.contains('x1') || !norm_fn.contains('x2') || !norm_fn.contains('y1')
			|| !norm_fn.contains('y2') {
			eprintln('FAIL [truncated_json_repair_and_compact_retry] normalize_plan_edit must prune full-canvas [0,0,1,1] regions')
			failed = true
		}
	} else {
		eprintln('FAIL [truncated_json_repair_and_compact_retry] normalize_plan_edit must prune full-canvas [0,0,1,1] regions')
		failed = true
	}
	agents := cache.get_raw('AGENTS.md') or { '' }
	if !agents.contains('TRUNCATED-JSON-REPAIR-AND-LAYER-PARITY') {
		eprintln('FAIL [truncated_json_repair_and_compact_retry] AGENTS.md missing TRUNCATED-JSON-REPAIR-AND-LAYER-PARITY')
		failed = true
	}
	if !agents.contains('ZERO-SERIAL-ORCHESTRATOR-BLOCKING') {
		eprintln('FAIL [truncated_json_repair_and_compact_retry] AGENTS.md missing ZERO-SERIAL-ORCHESTRATOR-BLOCKING')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [truncated_json_repair_and_compact_retry]')
	return true
}

// Gate P: full_coverage_and_cross_surface_wire_gate
fn rca_ext_check_p(mut cache RcaRepoCache) bool {
	if !cache.has_file('scripts/fast_verify.sh') {
		eprintln('FAIL [full_coverage_and_cross_surface_wire_gate] missing ${cache.root}/scripts/fast_verify.sh')
		return false
	}
	if !cache.has_file('AGENTS.md') {
		eprintln('FAIL [full_coverage_and_cross_surface_wire_gate] missing ${cache.root}/AGENTS.md')
		return false
	}
	req_tests := [
		'src/server/image_prompt_assist_layers_test.v',
		'src/server/image_prompt_assist_compose_test.v',
		'src/server/image_prompt_assist_test.v',
		'src/server/image_prompt_assist_wire_contract_test.v',
		'src/server/image_edit_smart_test.v',
		'src/server/image_routes_test.v',
		'src/diffusion/preproc_openpose_seg_test.v',
		'src/diffusion/unet_upsample_align_test.v',
		'src/diffusion/engine_assets_test.v',
	]
	fv_c := cache.get_hash('scripts/fast_verify.sh') or { '' }
	mut failed := false
	for t in req_tests {
		if !os.is_file('${cache.root}/${t}') {
			eprintln('FAIL [full_coverage_and_cross_surface_wire_gate] missing test file ${t}')
			failed = true
		}
		if !fv_c.contains(t) {
			eprintln('FAIL [full_coverage_and_cross_surface_wire_gate] ${t} not wired in scripts/fast_verify.sh')
			failed = true
		}
	}
	agents := cache.get_raw('AGENTS.md') or { '' }
	if !agents.contains('FULL-TEST-AND-CROSS-SURFACE-COVERAGE-ENFORCED') {
		eprintln('FAIL [full_coverage_and_cross_surface_wire_gate] AGENTS.md missing FULL-TEST-AND-CROSS-SURFACE-COVERAGE-ENFORCED')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [full_coverage_and_cross_surface_wire_gate]')
	return true
}

fn rca_call_args_contain_all(text string, fn_name string, needles []string) bool {
	pat := '${fn_name}('
	mut pos := 0
	for pos < text.len {
		idx := text.index_after_(pat, pos)
		if idx < 0 {
			return false
		}
		close := text.index_after_(')', idx + pat.len)
		if close > idx {
			args := text[idx + pat.len..close]
			mut ok := true
			for nd in needles {
				if !args.contains(nd) {
					ok = false
					break
				}
			}
			if ok {
				return true
			}
		}
		pos = idx + 1
	}
	return false
}

fn rca_call_args_contain_word(text string, fn_name string, word string) bool {
	pat := '${fn_name}('
	mut pos := 0
	for pos < text.len {
		idx := text.index_after_(pat, pos)
		if idx < 0 {
			return false
		}
		close := text.index_after_(')', idx + pat.len)
		if close > idx {
			if rca_has_word(text[idx + pat.len..close], word) {
				return true
			}
		}
		pos = idx + 1
	}
	return false
}

fn rca_has_if_ident(text string, ident string) bool {
	mut pos := 0
	for pos < text.len {
		idx := text.index_after_('if', pos)
		if idx < 0 {
			return false
		}
		if idx == 0 || !is_ident_char(text[idx - 1]) {
			mut k := idx + 2
			for k < text.len && rca_is_ws(text[k]) {
				k++
			}
			if k < text.len && text[k] == `(` {
				k++
				for k < text.len && rca_is_ws(text[k]) {
					k++
				}
				if rca_starts_at(text, k, ident) {
					k += ident.len
					for k < text.len && rca_is_ws(text[k]) {
						k++
					}
					if k < text.len && text[k] == `)` {
						return true
					}
				}
			}
		}
		pos = idx + 1
	}
	return false
}

// Gate Q: no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring
fn rca_ext_check_q(mut cache RcaRepoCache) bool {
	req := ['src/diffusion/preproc_neural.v', 'src/diffusion/engine_wiring.v',
		'src/diffusion/gpu_pipeline_multi.v', 'src/server/image_catalog_snapshot.v',
		'src/server/image_api_ext.v', 'web/admin.js']
	for r in req {
		if !cache.has_file(r) {
			eprintln('FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] missing ${cache.root}/${r}')
			return false
		}
	}
	mut failed := false
	pn_c := cache.get_c('src/diffusion/preproc_neural.v') or { '' }
	for f in ['pn_conv2d_nchw', 'pn_conv_transpose2d_nchw', 'pn_linear_rows'] {
		fn_body := rca_extract_fn(pn_c, f, false) or { '' }
		if fn_body.len == 0 || !fn_body.contains('\$if cuda ?') {
			eprintln('FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] preproc_neural.v ${f} missing \$if cuda ? GPU dispatch')
			failed = true
		}
	}
	ew_c := cache.get_c('src/diffusion/engine_wiring.v') or { '' }
	if !rca_call_args_contain_all(ew_c, 'set_run_callbacks', ['cancel_check', 'progress_cb']) {
		eprintln('FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] engine_wiring.v missing set_run_callbacks cancel_check/progress_cb wiring')
		failed = true
	}
	if !rca_has_assign_eq(ew_c, 'active_rt.cancel_check', 'eng.cancel_check') {
		eprintln('FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] engine_wiring.v missing active_rt.cancel_check = eng.cancel_check')
		failed = true
	}
	multi_c := cache.get_c('src/diffusion/gpu_pipeline_multi.v') or { '' }
	if !multi_c.contains('rt.cancel_check()') {
		eprintln('FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] gpu_pipeline_multi.v missing rt.cancel_check() in denoising loop')
		failed = true
	}
	snap_c := cache.get_c('src/server/image_catalog_snapshot.v') or { '' }
	if !rca_has_fn_decl(snap_c, 'catalog_lookup_model_arch') {
		eprintln('FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] image_catalog_snapshot.v missing fn catalog_lookup_model_arch()')
		failed = true
	}
	api_c := cache.get_c('src/server/image_api_ext.v') or { '' }
	lookup_fn := rca_extract_fn(api_c, 'lookup_image_model_arch', false) or { '' }
	if lookup_fn.len == 0 || !lookup_fn.contains('catalog_lookup_model_arch(')
		|| lookup_fn.contains('st.mu.@lock()') {
		eprintln('FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] lookup_image_model_arch must call catalog_lookup_model_arch() with zero st.mu.@lock()')
		failed = true
	}
	int_fn := rca_extract_fn(api_c, 'request_image_gen_interrupt', false) or { '' }
	if int_fn.len == 0 || !int_fn.contains('interrupt_epoch') {
		eprintln('FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] request_image_gen_interrupt must bump interrupt_epoch')
		failed = true
	}
	js_c := cache.get_c('web/admin.js') or { '' }
	req_fn := rca_extract_fn(js_c, 'reqJson', true) or { '' }
	if req_fn.len == 0 || !rca_call_args_contain_word(req_fn, 'reqJson', 'signal')
		|| !rca_call_args_contain_word(req_fn, 'reqRaw', 'signal') {
		eprintln('FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] reqJson must accept and forward signal to reqRaw')
		failed = true
	}
	int_blk := rca_window_literal(js_c, 'img_interrupt_btn', 20)
	if int_blk.len == 0 || !int_blk.contains('imgStudioAbortActiveOps()') {
		eprintln('FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] #img_interrupt_btn must invoke imgStudioAbortActiveOps()')
		failed = true
	}
	poll_blk := rca_window_const(js_c, 'pollImgProgress', 50)
	if poll_blk.len == 0 || !rca_has_if_ident(poll_blk, 'imgProgressInFlight') {
		eprintln('FAIL [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring] pollImgProgress must guard re-entrancy with imgProgressInFlight')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [no_cpu_neural_preproc_lockfree_catalog_and_interrupt_wiring]')
	return true
}

// Gate R: vlm_editor_ops_schema_and_admin_nocache
fn rca_ext_check_r(mut cache RcaRepoCache) bool {
	req := ['src/server/image_prompt_assist_plan.v', 'src/server/image_prompt_assist_ops.v',
		'src/server/router_dispatch.v']
	for r in req {
		if !cache.has_file(r) {
			eprintln('FAIL [vlm_editor_ops_schema_and_admin_nocache] missing ${cache.root}/${r}')
			return false
		}
	}
	mut failed := false
	pc := cache.get_c('src/server/image_prompt_assist_plan.v') or { '' }
	mut schema_line := ''
	for line in pc.split('\n') {
		if line.contains('Required minimal schema') {
			schema_line = line
			break
		}
	}
	if schema_line.len == 0 {
		eprintln("FAIL [vlm_editor_ops_schema_and_admin_nocache] image_prompt_assist_plan.v missing 'Required minimal schema' line")
		failed = true
	} else {
		if !schema_line.contains('"editor_ops":[]') {
			eprintln('FAIL [vlm_editor_ops_schema_and_admin_nocache] Required minimal schema missing "editor_ops":[]')
			failed = true
		}
		if !schema_line.contains('"skip_diffusion":false') {
			eprintln('FAIL [vlm_editor_ops_schema_and_admin_nocache] Required minimal schema missing "skip_diffusion":false')
			failed = true
		}
	}
	ops_c := cache.get_c('src/server/image_prompt_assist_ops.v') or { '' }
	if fn_body := rca_extract_fn(ops_c, 'prompt_assist_editor_ops_rules', false) {
		if !fn_body.contains('{"op":"') {
			eprintln('FAIL [vlm_editor_ops_schema_and_admin_nocache] prompt_assist_editor_ops_rules missing concrete {"op":" JSON example')
			failed = true
		}
		if !fn_body.contains('LIVE LAYER STACK:') {
			eprintln('FAIL [vlm_editor_ops_schema_and_admin_nocache] prompt_assist_editor_ops_rules missing LIVE LAYER STACK: targeting rule')
			failed = true
		}
	} else {
		eprintln('FAIL [vlm_editor_ops_schema_and_admin_nocache] image_prompt_assist_ops.v missing fn prompt_assist_editor_ops_rules()')
		failed = true
	}
	rtr_c := cache.get_c('src/server/router_dispatch.v') or { '' }
	for route in ['/admin', '/admin/app.js'] {
		arm := rca_extract_arm(rtr_c, route) or { '' }
		if arm.len == 0 || !arm.contains('.cache_control') || !arm.contains('no-cache') {
			eprintln("FAIL [vlm_editor_ops_schema_and_admin_nocache] router_dispatch.v '${route}' missing Cache-Control no-cache header")
			failed = true
		}
	}
	if failed {
		return false
	}
	println('PASS [vlm_editor_ops_schema_and_admin_nocache]')
	return true
}

fn run_escape_rca_ext_with_cache(mut cache RcaRepoCache) int {
	sh_files := rca_collect_scripts_sh(cache.root)
	mut rc := 0
	if !rca_ext_check_l(mut cache) {
		rc = 1
	}
	if !rca_ext_check_m(mut cache) {
		rc = 1
	}
	if !rca_ext_check_n(mut cache) {
		rc = 1
	}
	if !rca_ext_check_o(mut cache) {
		rc = 1
	}
	if !rca_ext_check_p(mut cache) {
		rc = 1
	}
	if !rca_ext_check_q(mut cache) {
		rc = 1
	}
	if !rca_ext_check_r(mut cache) {
		rc = 1
	}
	if !rca_ext_check_s(mut cache) {
		rc = 1
	}
	if !rca_ext_check_t(mut cache, sh_files) {
		rc = 1
	}
	if !rca_ext_check_u(mut cache, sh_files) {
		rc = 1
	}
	if !rca_ext_check_v(mut cache) {
		rc = 1
	}
	if !rca_ext_check_w(mut cache) {
		rc = 1
	}
	if !rca_ext_check_x(mut cache) {
		rc = 1
	}
	return rc
}

fn run_escape_rca_ext(repo_root string) int {
	clean_root := repo_root.trim_right('/')
	if !os.is_dir(clean_root) {
		eprintln('FATAL: repo not found: ${repo_root}')
		return 2
	}
	mut m := map[string]u8{}
	rca_add_ext_preload_entries(mut m)
	mut cache := rca_preload_cache(clean_root, m)
	return run_escape_rca_ext_with_cache(mut cache)
}
