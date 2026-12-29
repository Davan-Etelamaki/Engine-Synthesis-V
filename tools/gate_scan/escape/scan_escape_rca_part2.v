module escape

import corpus
import strings

fn rca_extract_attr_int(s string, attr string) int {
	needle := '${attr}="'
	idx := s.index(needle) or { return -1 }
	mut k := idx + needle.len
	start := k
	for k < s.len && corpus.is_digit(s[k]) {
		k++
	}
	if k > start && k < s.len && s[k] == `"` {
		return s[start..k].int()
	}
	return -1
}

fn rca_html_pass_max(html_clean string) int {
	mut mx := 0
	mut in_inp := false
	mut in_sel := false
	mut buf := ''
	for line in html_clean.split('\n') {
		if line.contains('<input') && line.contains('id="img_ai_edit_passes"') {
			in_inp = true
			buf = line
			v := rca_extract_attr_int(buf, 'max')
			if v > mx {
				mx = v
			}
			if v >= 0 || line.contains('>') {
				in_inp = false
			}
			continue
		}
		if in_inp {
			buf += ' ' + line
			v := rca_extract_attr_int(buf, 'max')
			if v > mx {
				mx = v
			}
			if v >= 0 || line.contains('>') {
				in_inp = false
			}
			continue
		}
		if line.contains('id="img_ai_edit_passes"') {
			in_sel = true
		}
		if in_sel {
			mut pos := 0
			for pos < line.len {
				oi := line.index_after_('<option', pos)
				if oi < 0 {
					break
				}
				v := rca_extract_attr_int(line[oi..], 'value')
				if v > mx {
					mx = v
				}
				pos = oi + 7
			}
			if line.contains('</select>') {
				in_sel = false
			}
		}
	}
	return mx
}

fn rca_js_pass_max(js_clean string) int {
	mut mx := 0
	for line in js_clean.split('\n') {
		if !line.contains('maxPasses') {
			continue
		}
		idx := line.index('maxPasses') or { continue }
		mut k := idx + 9
		for k < line.len && rca_is_blank(line[k]) {
			k++
		}
		if k >= line.len || line[k] != `=` {
			continue
		}
		if mi := line.index('Math.min(') {
			mut p := mi + 9
			for p < line.len && rca_is_blank(line[p]) {
				p++
			}
			start := p
			for p < line.len && corpus.is_digit(line[p]) {
				p++
			}
			if p > start {
				v := line[start..p].int()
				if v > mx {
					mx = v
				}
			}
		}
	}
	return mx
}

fn rca_srv_pass_max(srv_clean string) int {
	mut mx := 0
	for line in srv_clean.split('\n') {
		idx := line.index('max_passes') or { continue }
		mut k := idx + 10
		for k < line.len && rca_is_blank(line[k]) {
			k++
		}
		if k >= line.len || line[k] != `=` {
			continue
		}
		k++
		for k < line.len && rca_is_blank(line[k]) {
			k++
		}
		if !rca_starts_at(line, k, 'clamp_int(') {
			continue
		}
		// find , 1, N)
		mut pos := k + 10
		for pos < line.len {
			ci := line.index_after_(',', pos)
			if ci < 0 {
				break
			}
			mut p := ci + 1
			for p < line.len && rca_is_blank(line[p]) {
				p++
			}
			if p < line.len && line[p] == `1` {
				p++
				if p < line.len && line[p] == `,` {
					p++
					for p < line.len && rca_is_blank(line[p]) {
						p++
					}
					start := p
					for p < line.len && corpus.is_digit(line[p]) {
						p++
					}
					if p > start {
						mut q := p
						for q < line.len && rca_is_blank(line[q]) {
							q++
						}
						if q < line.len && line[q] == `)` {
							v := line[start..p].int()
							if v > mx {
								mx = v
							}
						}
					}
				}
			}
			pos = ci + 1
		}
	}
	return mx
}

fn rca_review_edit_block(srv_clean string) string {
	mut active := false
	mut buf := strings.new_builder(256)
	mut ln := 0
	for line in srv_clean.split('\n') {
		if !active {
			if idx := line.index('satisfied') {
				mut k := idx + 9
				for k < line.len && rca_is_blank(line[k]) {
					k++
				}
				if rca_starts_at(line, k, ':=') {
					k += 2
					for k < line.len && rca_is_blank(line[k]) {
						k++
					}
					if rca_starts_at(line, k, 'if') && k + 2 < line.len && rca_is_blank(line[k + 2]) {
						k += 2
						for k < line.len && rca_is_blank(line[k]) {
							k++
						}
						if rca_starts_at(line, k, 'rev.pass_index') {
							active = true
						}
					}
				}
			}
		}
		if active {
			buf.write_u8(` `)
			buf.write_string(line)
			if line.contains('review_fields') {
				return buf.str()
			}
			ln++
			if ln > 20 {
				return buf.str()
			}
		}
	}
	return ''
}

fn rca_has_else_true(block string) bool {
	mut pos := 0
	for pos < block.len {
		idx := block.index_after_('else', pos)
		if idx < 0 {
			return false
		}
		mut k := idx + 4
		for k < block.len && rca_is_ws(block[k]) {
			k++
		}
		if k < block.len && block[k] == `{` {
			k++
			for k < block.len && rca_is_ws(block[k]) {
				k++
			}
			if rca_starts_at(block, k, 'true') {
				k += 4
				for k < block.len && rca_is_ws(block[k]) {
					k++
				}
				if k < block.len && block[k] == `}` {
					return true
				}
			}
		}
		pos = idx + 1
	}
	return false
}

fn rca_has_canvas_rev_eq(js_clean string) bool {
	mut pos := 0
	for pos < js_clean.len {
		idx := js_clean.index_after_('imgStudioCanvasRev', pos)
		if idx < 0 {
			return false
		}
		mut k := idx + 'imgStudioCanvasRev'.len
		for k < js_clean.len && rca_is_ws(js_clean[k]) {
			k++
		}
		if rca_starts_at(js_clean, k, '===') {
			k += 3
		} else if rca_starts_at(js_clean, k, '==') {
			k += 2
		} else {
			pos = idx + 1
			continue
		}
		for k < js_clean.len && rca_is_ws(js_clean[k]) {
			k++
		}
		if rca_starts_at(js_clean, k, 'imgStudioLastAiEditCanvasRev') {
			return true
		}
		pos = idx + 1
	}
	return false
}

// Check G: recursive_ai_edit_pass_cap_parity
fn rca_check_g_pass_cap(mut cache RcaRepoCache) bool {
	html_clean := cache.get_html('web/admin.html') or {
		eprintln('FAIL [recursive_ai_edit_pass_cap_parity] missing ${cache.root}/web/admin.html')
		return false
	}
	js_clean := cache.get_c('web/admin.js') or {
		eprintln('FAIL [recursive_ai_edit_pass_cap_parity] missing ${cache.root}/web/admin.js')
		return false
	}
	srv_clean := cache.get_c('src/server/prompt_assist/image_prompt_assist.v') or {
		eprintln('FAIL [recursive_ai_edit_pass_cap_parity] missing ${cache.root}/src/server/prompt_assist/image_prompt_assist.v')
		return false
	}
	mut failed := false
	html_max := rca_html_pass_max(html_clean)
	if html_max < 20 {
		eprintln('FAIL [recursive_ai_edit_pass_cap_parity] web/admin.html img_ai_edit_passes max=${html_max} (< 20)')
		failed = true
	}
	js_max := rca_js_pass_max(js_clean)
	if js_max < 20 {
		eprintln('FAIL [recursive_ai_edit_pass_cap_parity] web/admin.js maxPasses clamp=${js_max} (< 20)')
		failed = true
	}
	srv_max := rca_srv_pass_max(srv_clean)
	if srv_max < 20 {
		eprintln('FAIL [recursive_ai_edit_pass_cap_parity] image_prompt_assist.v max_passes clamp=${srv_max} (< 20)')
		failed = true
	}
	rev_block := rca_review_edit_block(srv_clean)
	if rev_block.len == 0 {
		eprintln('FAIL [recursive_ai_edit_pass_cap_parity] image_prompt_assist.v missing review_edit satisfied block')
		failed = true
	} else if rca_has_else_true(rev_block) || !rca_has_word(rev_block, 'false') {
		eprintln('FAIL [recursive_ai_edit_pass_cap_parity] image_prompt_assist.v review_edit must not default satisfied to true when passes remain')
		failed = true
	}
	if rca_has_canvas_rev_eq(js_clean) {
		eprintln('FAIL [recursive_ai_edit_pass_cap_parity] web/admin.js must not auto-overwrite existing canvas via imgStudioCanvasRev === imgStudioLastAiEditCanvasRev')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [recursive_ai_edit_pass_cap_parity]')
	return true
}

fn rca_has_eq_expr(text string, lhs string, rhs string) bool {
	mut pos := 0
	for pos < text.len {
		idx := text.index_after_(lhs, pos)
		if idx < 0 {
			return false
		}
		mut k := idx + lhs.len
		for k < text.len && rca_is_ws(text[k]) {
			k++
		}
		if rca_starts_at(text, k, '==') {
			k += 2
			for k < text.len && rca_is_ws(text[k]) {
				k++
			}
			if rca_starts_at(text, k, rhs) {
				return true
			}
		}
		pos = idx + 1
	}
	return false
}

// Check H: prompt_assist_no_thinking_truncation
fn rca_check_h_no_thinking(mut cache RcaRepoCache) bool {
	srv_clean := cache.get_c('src/server/prompt_assist/image_prompt_assist.v') or {
		eprintln('FAIL [prompt_assist_no_thinking_truncation] missing ${cache.root}/src/server/prompt_assist/image_prompt_assist.v')
		return false
	}
	mut failed := false
	mut body_fn := rca_extract_fn(srv_clean, 'build_prompt_assist_upstream_body_ex', false) or { '' }
	if body_fn.len == 0 {
		if plan_clean := cache.get_c('src/server/prompt_assist/image_prompt_assist_plan.v') {
			body_fn = rca_extract_fn(plan_clean, 'build_prompt_assist_upstream_body_ex', false) or {
				''
			}
		}
	}
	if body_fn.len == 0 {
		eprintln('FAIL [prompt_assist_no_thinking_truncation] build_prompt_assist_upstream_body_ex not found in ${cache.root}/src/server/prompt_assist/image_prompt_assist.v or ${cache.root}/src/server/prompt_assist/image_prompt_assist_plan.v')
		failed = true
	} else {
		if !rca_json_kv_matches(body_fn, 'reasoning_effort', 'none') {
			eprintln('FAIL [prompt_assist_no_thinking_truncation] missing "reasoning_effort":"none" in build_prompt_assist_upstream_body_ex')
			failed = true
		}
		if body_fn.contains('"response_format"') {
			eprintln('FAIL [prompt_assist_no_thinking_truncation] forbidden "response_format" in build_prompt_assist_upstream_body_ex')
			failed = true
		}
	}
	mut check_name := 'extract_chat_completion_content_with_reason'
	mut check_fn := rca_extract_fn(srv_clean, 'extract_chat_completion_content_with_reason', false) or {
		''
	}
	if check_fn.len == 0 {
		check_name = 'extract_chat_completion_content'
		check_fn = rca_extract_fn(srv_clean, 'extract_chat_completion_content', false) or { '' }
	}
	if check_fn.len == 0 {
		eprintln('FAIL [prompt_assist_no_thinking_truncation] extract_chat_completion_content_with_reason not found in ${cache.root}/src/server/prompt_assist/image_prompt_assist.v')
		failed = true
	} else {
		if !rca_has_eq_expr(check_fn, 'trim_space().len', '0')
			|| !check_fn.contains('return error(') {
			eprintln('FAIL [prompt_assist_no_thinking_truncation] ${check_name} lacks fail-closed empty content check')
			failed = true
		}
		if !rca_has_eq_expr(check_fn, 'finish_reason', "'length'") {
			eprintln("FAIL [prompt_assist_no_thinking_truncation] ${check_name} lacks finish_reason == 'length' check")
			failed = true
		}
		if !rca_has_word(check_fn, 'reasoning_content') {
			eprintln('FAIL [prompt_assist_no_thinking_truncation] ${check_name} lacks reasoning_content diagnostic check')
			failed = true
		}
	}
	if failed {
		return false
	}
	println('PASS [prompt_assist_no_thinking_truncation]')
	return true
}

fn rca_has_textarea_rows4(html_clean string) bool {
	mut in_ta := false
	mut buf := ''
	for line in html_clean.split('\n') {
		if idx := line.index('<textarea') {
			after := idx + 9
			if after >= line.len || rca_is_blank(line[after]) || line[after] == `>` {
				in_ta = true
				buf = line
				if line.contains('>') {
					in_ta = false
					if buf.contains('id="img_ai_edit_input"')
						&& rca_extract_attr_int(buf, 'rows') >= 4 {
						return true
					}
				}
				continue
			}
		}
		if in_ta {
			buf += ' ' + line
			if line.contains('>') {
				in_ta = false
				if buf.contains('id="img_ai_edit_input"')
					&& rca_extract_attr_int(buf, 'rows') >= 4 {
					return true
				}
			}
		}
	}
	return false
}

fn rca_prompt_assist_windows(js_clean string) string {
	lines := js_clean.split('\n')
	mut out := strings.new_builder(1024)
	for i, line in lines {
		if idx := line.index('/v1/image/prompt-assist') {
			after := idx + '/v1/image/prompt-assist'.len
			if after < line.len && line[after] != `/` {
				start := if i > 45 { i - 45 } else { 0 }
				mut end := i + 46
				if end > lines.len {
					end = lines.len
				}
				for k := start; k < end; k++ {
					out.write_string(lines[k])
					out.write_u8(`\n`)
				}
			}
		}
	}
	return out.str()
}

// Check I: ai_edit_chat_and_textarea_contract
fn rca_check_i_chat_textarea(mut cache RcaRepoCache) bool {
	html_clean := cache.get_html('web/admin.html') or {
		eprintln('FAIL [ai_edit_chat_and_textarea_contract] missing ${cache.root}/web/admin.html')
		return false
	}
	js_clean := cache.get_c('web/admin.js') or {
		eprintln('FAIL [ai_edit_chat_and_textarea_contract] missing ${cache.root}/web/admin.js')
		return false
	}
	srv_clean := cache.get_c('src/server/prompt_assist/image_prompt_assist.v') or {
		eprintln('FAIL [ai_edit_chat_and_textarea_contract] missing ${cache.root}/src/server/prompt_assist/image_prompt_assist.v')
		return false
	}
	mut failed := false
	if !rca_has_textarea_rows4(html_clean) {
		eprintln('FAIL [ai_edit_chat_and_textarea_contract] web/admin.html must define <textarea id="img_ai_edit_input" rows>=4> (not <input>)')
		failed = true
	}
	for req_id in ['img_ai_edit_chat_log', 'img_ai_edit_chat_reset_btn', 'img_ai_edit_refine_prev'] {
		if !html_clean.contains('id="${req_id}"') {
			eprintln('FAIL [ai_edit_chat_and_textarea_contract] web/admin.html missing id="${req_id}"')
			failed = true
		}
	}
	pa_windows := rca_prompt_assist_windows(js_clean)
	if !rca_has_word(pa_windows, 'chat_history') || !rca_has_word(pa_windows, 'user_feedback') {
		eprintln('FAIL [ai_edit_chat_and_textarea_contract] web/admin.js /v1/image/prompt-assist payload must include chat_history and user_feedback')
		failed = true
	}
	if hdl_fn := rca_extract_fn(srv_clean, 'handle_image_prompt_assist', false) {
		if !hdl_fn.contains('normalize_prompt_assist_chat_history')
			&& !hdl_fn.contains("m['chat_history']") && !hdl_fn.contains('m["chat_history"]') {
			eprintln('FAIL [ai_edit_chat_and_textarea_contract] handle_image_prompt_assist must parse chat_history')
			failed = true
		}
		if !hdl_fn.contains("m['user_feedback']") && !hdl_fn.contains('m["user_feedback"]') {
			eprintln('FAIL [ai_edit_chat_and_textarea_contract] handle_image_prompt_assist must parse user_feedback')
			failed = true
		}
	} else {
		eprintln('FAIL [ai_edit_chat_and_textarea_contract] handle_image_prompt_assist not found in ${cache.root}/src/server/prompt_assist/image_prompt_assist.v')
		failed = true
	}
	mut body_fn := rca_extract_fn(srv_clean, 'build_prompt_assist_upstream_body_ex', false) or { '' }
	if body_fn.len == 0 {
		if plan_clean := cache.get_c('src/server/prompt_assist/image_prompt_assist_plan.v') {
			body_fn = rca_extract_fn(plan_clean, 'build_prompt_assist_upstream_body_ex', false) or {
				''
			}
		}
	}
	if body_fn.len == 0 {
		eprintln('FAIL [ai_edit_chat_and_textarea_contract] build_prompt_assist_upstream_body_ex not found in ${cache.root}/src/server/prompt_assist/image_prompt_assist.v or ${cache.root}/src/server/prompt_assist/image_prompt_assist_plan.v')
		failed = true
	} else if !body_fn.contains('rev.chat_history') || !body_fn.contains('rev.user_feedback') {
		eprintln('FAIL [ai_edit_chat_and_textarea_contract] build_prompt_assist_upstream_body_ex must thread rev.chat_history and rev.user_feedback')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [ai_edit_chat_and_textarea_contract]')
	return true
}

// Check J: ai_edit_compositional_refs_contract
fn rca_check_j_compositional_refs(mut cache RcaRepoCache) bool {
	mut failed := false
	if compose_clean := cache.get_c('src/server/prompt_assist/image_prompt_assist_compose.v') {
		for tok in ['parse_prompt_assist_named_refs_ex', 'parse_raw_save_references',
			'parse_raw_composite_ops', 'prompt_assist_regions_all_background_labels',
			'parse_prompt_assist_workflow_plan_input'] {
			if !rca_has_fn_decl(compose_clean, tok) {
				eprintln('FAIL [ai_edit_compositional_refs_contract] image_prompt_assist_compose.v missing fn ${tok}()')
				failed = true
			}
		}
		if !rca_has_word(compose_clean, 'PromptAssistWorkflowStep') {
			eprintln('FAIL [ai_edit_compositional_refs_contract] image_prompt_assist_compose.v missing PromptAssistWorkflowStep')
			failed = true
		}
	} else {
		eprintln('FAIL [ai_edit_compositional_refs_contract] missing ${cache.root}/src/server/prompt_assist/image_prompt_assist_compose.v')
		failed = true
	}
	if srv_clean := cache.get_c('src/server/prompt_assist/image_prompt_assist.v') {
		for tok in ['named_references', 'save_references', 'composite_ops', 'base_image',
			'workflow_plan'] {
			if !rca_has_word(srv_clean, tok) {
				eprintln("FAIL [ai_edit_compositional_refs_contract] image_prompt_assist.v missing '${tok}'")
				failed = true
			}
		}
	} else {
		eprintln('FAIL [ai_edit_compositional_refs_contract] missing ${cache.root}/src/server/prompt_assist/image_prompt_assist.v')
		failed = true
	}
	if plan_clean := cache.get_c('src/server/prompt_assist/image_prompt_assist_plan.v') {
		if !rca_has_call(plan_clean, 'prompt_assist_regions_all_background_labels') {
			eprintln('FAIL [ai_edit_compositional_refs_contract] image_prompt_assist_plan.v missing call to prompt_assist_regions_all_background_labels()')
			failed = true
		}
		if !rca_has_fn_decl(plan_clean, 'parse_prompt_assist_region_tuple') {
			eprintln('FAIL [ai_edit_compositional_refs_contract] image_prompt_assist_plan.v missing fn parse_prompt_assist_region_tuple()')
			failed = true
		}
	} else {
		eprintln('FAIL [ai_edit_compositional_refs_contract] missing ${cache.root}/src/server/prompt_assist/image_prompt_assist_plan.v')
		failed = true
	}
	if html_clean := cache.get_html('web/admin.html') {
		for tok in ['img_ai_edit_workflow_plan', 'img_ai_edit_plan_only_btn'] {
			if !html_clean.contains('id="${tok}"') {
				eprintln('FAIL [ai_edit_compositional_refs_contract] web/admin.html missing id="${tok}"')
				failed = true
			}
		}
	} else {
		eprintln('FAIL [ai_edit_compositional_refs_contract] missing ${cache.root}/web/admin.html')
		failed = true
	}
	if js_clean := cache.get_c('web/admin.js') {
		if !rca_has_js_fn_decl(js_clean, 'imgStudioComposeReferenceCanvas')
			&& !rca_line_has_const_assign(js_clean, 'imgStudioComposeReferenceCanvas') {
			eprintln('FAIL [ai_edit_compositional_refs_contract] web/admin.js missing imgStudioComposeReferenceCanvas')
			failed = true
		}
		for tok in ['save_references', 'composite_ops', 'base_image', 'named_references', 'mask_b64',
			'active_controlnets', 'workflow_plan', 'imgStudioPlanAiEditWorkflowOnly'] {
			if !rca_has_word(js_clean, tok) {
				eprintln("FAIL [ai_edit_compositional_refs_contract] web/admin.js missing '${tok}'")
				failed = true
			}
		}
	} else {
		eprintln('FAIL [ai_edit_compositional_refs_contract] missing ${cache.root}/web/admin.js')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [ai_edit_compositional_refs_contract]')
	return true
}

// Check K: prompt_assist_robust_json_extract_and_retry
fn rca_check_k_robust_json(mut cache RcaRepoCache) bool {
	mut failed := false
	if compose_clean := cache.get_c('src/server/prompt_assist/image_prompt_assist_compose.v') {
		for tok in ['extract_balanced_json_object', 'sanitize_llm_json_object',
			'decode_prompt_assist_json_object'] {
			if !rca_has_fn_decl(compose_clean, tok) {
				eprintln('FAIL [prompt_assist_robust_json_extract_and_retry] image_prompt_assist_compose.v missing fn ${tok}()')
				failed = true
			}
		}
	} else {
		eprintln('FAIL [prompt_assist_robust_json_extract_and_retry] missing ${cache.root}/src/server/prompt_assist/image_prompt_assist_compose.v')
		failed = true
	}
	if srv_clean := cache.get_c('src/server/prompt_assist/image_prompt_assist.v') {
		mut fmt_fn := rca_extract_fn(srv_clean, 'format_prompt_assist_response_typed', false) or {
			''
		}
		if fmt_fn.len == 0 {
			fmt_fn = rca_extract_fn(srv_clean, 'format_prompt_assist_response_ex', false) or { '' }
		}
		if fmt_fn.len == 0 {
			eprintln('FAIL [prompt_assist_robust_json_extract_and_retry] format_prompt_assist_response_typed/ex not found in ${cache.root}/src/server/prompt_assist/image_prompt_assist.v')
			failed = true
		} else {
			if !rca_has_call(fmt_fn, 'decode_prompt_assist_json_object') {
				eprintln('FAIL [prompt_assist_robust_json_extract_and_retry] format_prompt_assist_response_typed/ex must call decode_prompt_assist_json_object()')
				failed = true
			}
			if fmt_fn.contains("!json_candidate.starts_with('{')") {
				eprintln("FAIL [prompt_assist_robust_json_extract_and_retry] format_prompt_assist_response_typed/ex must not use !json_candidate.starts_with('{')")
				failed = true
			}
			if !rca_has_word(fmt_fn, 'parse_error') {
				eprintln('FAIL [prompt_assist_robust_json_extract_and_retry] format_prompt_assist_response_typed/ex must emit parse_error')
				failed = true
			}
		}
		if hdl_fn := rca_extract_fn(srv_clean, 'handle_image_prompt_assist', false) {
			if !rca_has_word(hdl_fn, 'extract_chat_completion_content_with_reason') {
				eprintln('FAIL [prompt_assist_robust_json_extract_and_retry] handle_image_prompt_assist must call extract_chat_completion_content_with_reason')
				failed = true
			}
			if !rca_has_word(hdl_fn, 'finish_reason') {
				eprintln('FAIL [prompt_assist_robust_json_extract_and_retry] handle_image_prompt_assist must log finish_reason on parse failure')
				failed = true
			}
		} else {
			eprintln('FAIL [prompt_assist_robust_json_extract_and_retry] handle_image_prompt_assist not found in ${cache.root}/src/server/prompt_assist/image_prompt_assist.v')
			failed = true
		}
	} else {
		eprintln('FAIL [prompt_assist_robust_json_extract_and_retry] missing ${cache.root}/src/server/prompt_assist/image_prompt_assist.v')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [prompt_assist_robust_json_extract_and_retry]')
	return true
}

fn rca_has_vision_label_before_url(vis_fn string) bool {
	mut lbl := false
	for line in vis_fn.split('\n') {
		if line.contains('Image \${img_num} (') {
			lbl = true
		}
		if lbl && line.contains('image_url') {
			return true
		}
	}
	return false
}

// Check L: ref_schema_ui_exl3_and_qwen_forwarding
fn rca_check_l_ref_schema(mut cache RcaRepoCache) bool {
	req := ['src/server/prompt_assist/image_prompt_assist_plan.v', 'src/server/prompt_assist/image_prompt_assist_compose.v',
		'web/admin.js', 'src/diffusion/core/exl3_linear.v', 'src/diffusion/engine/pipeline_qwen.v',
		'src/diffusion/engine/engine.v', 'src/diffusion/core/types.v', 'src/diffusion/preproc/preproc_runtime.v']
	for r in req {
		if !cache.has_file(r) {
			eprintln('FAIL [ref_schema_ui_exl3_and_qwen_forwarding] missing ${cache.root}/${r}')
			return false
		}
	}
	mut failed := false
	pc := cache.get_c('src/server/prompt_assist/image_prompt_assist_plan.v') or { '' }
	for tok in ['"base_image":"original"', '"save_references":[]', '"composite_ops":[]',
		'"workflow_plan":[]', '"current_step_index":0'] {
		if !pc.contains(tok) {
			eprintln('FAIL [ref_schema_ui_exl3_and_qwen_forwarding] plan.v missing ${tok}')
			failed = true
		}
	}
	vis_fn := rca_extract_fn(pc, 'build_prompt_assist_vision_content', false) or { '' }
	if !rca_has_vision_label_before_url(vis_fn) {
		eprintln('FAIL [ref_schema_ui_exl3_and_qwen_forwarding] build_prompt_assist_vision_content missing inline Image label before image_url')
		failed = true
	}
	norm_fn := rca_extract_fn(pc, 'normalize_plan_edit', false) or { '' }
	if !norm_fn.contains('input.has_composite_ops') || !norm_fn.contains("'composite'") {
		eprintln("FAIL [ref_schema_ui_exl3_and_qwen_forwarding] normalize_plan_edit must preserve 'composite' on input.has_composite_ops")
		failed = true
	}
	cc := cache.get_c('src/server/prompt_assist/image_prompt_assist_compose.v') or { '' }
	for tok in ['parse_prompt_assist_ref_images_dedup', 'build_prompt_assist_image_manifest',
		'pixel_coords_gt_1', 'composite_op_dropped'] {
		if !cc.contains(tok) {
			eprintln('FAIL [ref_schema_ui_exl3_and_qwen_forwarding] compose.v missing ${tok}')
			failed = true
		}
	}
	jc := cache.get_c('web/admin.js') or { '' }
	for tok in ['imgStudioUnionHarmonizeMaskRegions', 'harmonizeRegions', 'skippedOps',
		'genDrawer.open = true', 'imgStudioUserEditedCfg', 'img_edit_resize_mode',
		'imgStudioReadyPreprocModes'] {
		if !jc.contains(tok) {
			eprintln('FAIL [ref_schema_ui_exl3_and_qwen_forwarding] web/admin.js missing ${tok}')
			failed = true
		}
	}
	bp_fn := rca_extract_fn(jc, 'imgStudioBuildPayload', true) or { '' }
	if !bp_fn.contains('payload.strength =') {
		eprintln('FAIL [ref_schema_ui_exl3_and_qwen_forwarding] imgStudioBuildPayload missing payload.strength =')
		failed = true
	}
	ec := cache.get_c('src/diffusion/core/exl3_linear.v') or { '' }
	if !ec.contains('0x00DCD12D') || !ec.contains('exl3_validate_suh_svh_meta') {
		eprintln('FAIL [ref_schema_ui_exl3_and_qwen_forwarding] exl3_linear.v missing 0x00DCD12D or exl3_validate_suh_svh_meta')
		failed = true
	}
	qc := cache.get_c('src/diffusion/engine/pipeline_qwen.v') or { '' }
	if !qc.contains('...req.base') {
		eprintln('FAIL [ref_schema_ui_exl3_and_qwen_forwarding] pipeline_qwen.v missing ...req.base')
		failed = true
	}
	eng_raw := cache.get_raw('src/diffusion/engine/engine.v') or { '' }
	if !eng_raw.contains('mask_feather=0') {
		eprintln('FAIL [ref_schema_ui_exl3_and_qwen_forwarding] engine.v missing single-feather mask_feather=0 contract')
		failed = true
	}
	tc := cache.get_c('src/diffusion/core/types.v') or { '' }
	if !rca_has_word(tc, 'EditResizeMode') || !rca_has_word(tc, 'parse_edit_resize_mode') {
		eprintln('FAIL [ref_schema_ui_exl3_and_qwen_forwarding] types.v missing EditResizeMode or parse_edit_resize_mode')
		failed = true
	}
	ptc := cache.get_c('src/diffusion/preproc/preproc_runtime.v') or { '' }
	if !rca_has_word(ptc, 'ready_neural_preprocessors') {
		eprintln('FAIL [ref_schema_ui_exl3_and_qwen_forwarding] preproc_runtime.v missing ready_neural_preprocessors')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [ref_schema_ui_exl3_and_qwen_forwarding]')
	return true
}
