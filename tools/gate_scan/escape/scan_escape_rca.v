module escape

import corpus
import os
import strings

fn rca_has_spaced_pair(text string, a string, b string) bool {
	mut pos := 0
	for pos < text.len {
		idx := text.index_after_(a, pos)
		if idx < 0 {
			return false
		}
		mut k := idx + a.len
		mut sp := 0
		for k < text.len && rca_is_ws(text[k]) {
			sp++
			k++
		}
		if sp >= 1 && rca_starts_at(text, k, b) {
			return true
		}
		pos = idx + 1
	}
	return false
}

fn rca_has_assign_eq(text string, lhs string, rhs string) bool {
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
		if k < text.len && text[k] == `=` && (k + 1 >= text.len || text[k + 1] != `=`) {
			k++
			for k < text.len && rca_is_ws(text[k]) {
				k++
			}
			if rca_starts_at(text, k, rhs) {
				end := k + rhs.len
				if end >= text.len || !corpus.is_ident_char(text[end]) {
					return true
				}
			}
		}
		pos = idx + 1
	}
	return false
}

fn rca_kv_multiplies_num_layers(body string) bool {
	// Matches (\*|checked_mul_u64\([^)]*,)\s*(u64\()?cfg\.num_layers\)|cfg\.num_layers\)?\s*\*
	for line in body.split('\n') {
		mut pos := 0
		for pos < line.len {
			idx := line.index_after_('cfg.num_layers', pos)
			if idx < 0 {
				break
			}
			// Check after: optional ')' then optional spaces then '*'
			mut after := idx + 'cfg.num_layers'.len
			if after < line.len && line[after] == `)` {
				after++
			}
			for after < line.len && rca_is_ws(line[after]) {
				after++
			}
			if after < line.len && line[after] == `*` {
				return true
			}
			// Check before: optional 'u64(' then optional spaces then '*' or 'checked_mul_u64(...,'
			mut before := idx
			if before >= 4 && line[before - 4..before] == 'u64(' {
				before -= 4
			}
			for before > 0 && rca_is_ws(line[before - 1]) {
				before--
			}
			if before > 0 && line[before - 1] == `*` {
				return true
			}
			if before > 0 && line[before - 1] == `,` {
				prefix := line[..before]
				cm := prefix.last_index('checked_mul_u64(') or { -1 }
				if cm >= 0 && !prefix[cm..].contains(')') {
					return true
				}
			}
			pos = idx + 1
		}
	}
	return false
}

fn rca_has_sim_multistep_ge20(text string) bool {
	needle := 'gpu_buf_scope_sim_multistep'
	mut pos := 0
	for pos < text.len {
		idx := text.index_after_(needle, pos)
		if idx < 0 {
			return false
		}
		mut k := idx + needle.len
		for k < text.len && rca_is_blank(text[k]) {
			k++
		}
		if k < text.len && text[k] == `(` {
			k++
			for k < text.len && rca_is_blank(text[k]) {
				k++
			}
			start := k
			for k < text.len && corpus.is_digit(text[k]) {
				k++
			}
			if k > start && text[start..k].int() >= 20 {
				return true
			}
		}
		pos = idx + 1
	}
	return false
}

fn rca_list_files_recursive_matching(dir string, suffix string) []string {
	if !os.is_dir(dir) {
		return []string{}
	}
	all := corpus.walk_corpus(dir, corpus.default_skip_dirs())
	mut out := []string{}
	for f in all {
		if suffix.len == 0 || f.ends_with(suffix) {
			out << f
		}
	}
	out.sort()
	return out
}

fn rca_hydrate_modular_web(mut cache RcaRepoCache) bool {
	partials := rca_list_files_recursive_matching('${cache.root}/web/admin/partials', '.html')
	if partials.len > 0 {
		base_html_exists := cache.has_file('web/admin.html')
		mut hsb := strings.new_builder(8192)
		if base_html_exists {
			if base_h := cache.get_html('web/admin.html') {
				hsb.write_string(base_h)
				hsb.write_u8(`\n`)
			}
		}
		for pf in partials {
			mut mf := corpus.open_mapped_file(pf) or {
				eprintln('FAIL [hydrate_modular_web] failed to open ${pf}: ${err}')
				return false
			}
			hsb.write_string(rca_strip_html_bytes(mf.bytes()))
			hsb.write_u8(`\n`)
			mf.close()
		}
		mut fd := cache.files['web/admin.html'] or {
			RcaFileData{
				rel:    'web/admin.html'
				exists: base_html_exists
				lines:  1
			}
		}
		fd.exists = base_html_exists
		fd.html_clean = hsb.str()
		if fd.lines < 0 {
			fd.lines = 1
		}
		cache.files['web/admin.html'] = fd
	}
	js_mods := rca_list_files_recursive_matching('${cache.root}/web/admin/js', '.js')
	if js_mods.len > 0 {
		base_js_exists := cache.has_file('web/admin.js')
		mut jsb := strings.new_builder(16384)
		if base_js_exists {
			if base_j := cache.get_c('web/admin.js') {
				jsb.write_string(base_j)
				jsb.write_u8(`\n`)
			}
		}
		for jf in js_mods {
			mut mf := corpus.open_mapped_file(jf) or {
				eprintln('FAIL [hydrate_modular_web] failed to open ${jf}: ${err}')
				return false
			}
			jsb.write_string(rca_strip_c_bytes(mf.bytes(), true))
			jsb.write_u8(`\n`)
			mf.close()
		}
		mut fd := cache.files['web/admin.js'] or {
			RcaFileData{
				rel:    'web/admin.js'
				exists: base_js_exists
				lines:  1
			}
		}
		fd.exists = base_js_exists
		fd.c_clean = jsb.str()
		if fd.lines < 0 {
			fd.lines = 1
		}
		cache.files['web/admin.js'] = fd
	}
	return true
}

// Check A: arena_bounded_reusable_chunks
fn rca_check_a_arena(mut cache RcaRepoCache) bool {
	helper_rel := 'src/diffusion/gpu_weights/gpu_runner.v'
	qwen_rel := 'src/diffusion/gpu_qwen/gpu_qwen_dit.v'
	helper_clean := cache.get_c(helper_rel) or {
		eprintln('FAIL [arena_bounded_reusable_chunks] missing ${cache.root}/${helper_rel}')
		return false
	}
	mut failed := false
	if !rca_has_spaced_pair(helper_clean, 'struct', 'GpuArenaBlock')
		|| !rca_has_spaced_pair(helper_clean, 'blocks', '[]GpuArenaBlock') {
		eprintln('FAIL [arena_bounded_reusable_chunks] missing struct GpuArenaBlock / blocks []GpuArenaBlock')
		failed = true
	}
	if reset_body := rca_extract_fn(helper_clean, 'reset', false) {
		if !rca_has_assign_eq(reset_body, 'cur_idx', '0') {
			eprintln('FAIL [arena_bounded_reusable_chunks] reset() must rewind cur_idx = 0')
			failed = true
		}
	} else {
		eprintln('FAIL [arena_bounded_reusable_chunks] reset() must rewind cur_idx = 0')
		failed = true
	}
	if cap_body := rca_extract_fn(helper_clean, 'gpu_buf_scope_next_chunk_cap', false) {
		if !rca_has_word(cap_body, 'gpu_buf_arena_max_chunk') {
			eprintln('FAIL [arena_bounded_reusable_chunks] gpu_buf_scope_next_chunk_cap must bound by gpu_buf_arena_max_chunk')
			failed = true
		}
	} else {
		eprintln('FAIL [arena_bounded_reusable_chunks] gpu_buf_scope_next_chunk_cap must bound by gpu_buf_arena_max_chunk')
		failed = true
	}
	if qwen_clean := cache.get_c(qwen_rel) {
		for kv_fn in ['ensure_kv_all', 'ensure_kv_all_b2'] {
			if kv_body := rca_extract_fn(qwen_clean, kv_fn, false) {
				if rca_kv_multiplies_num_layers(kv_body) {
					eprintln('FAIL [arena_bounded_reusable_chunks] ${kv_fn} must not multiply slab size by cfg.num_layers')
					failed = true
				}
			} else {
				eprintln('FAIL [arena_bounded_reusable_chunks] ${kv_fn} not found in ${cache.root}/${qwen_rel}')
				failed = true
			}
		}
	} else {
		eprintln('FAIL [arena_bounded_reusable_chunks] missing ${cache.root}/${qwen_rel}')
		failed = true
	}
	diff_dir := '${cache.root}/src/diffusion'
	if !os.is_dir(diff_dir) {
		eprintln('FAIL [arena_bounded_reusable_chunks] missing ${diff_dir}')
		return false
	}
	test_files := rca_list_files_recursive_matching(diff_dir, '_test.v')
	sim_flags := corpus.parallel_map[bool](test_files, fn (chunk []string) bool {
		for f in chunk {
			mut mf := corpus.open_mapped_file(f) or { continue }
			bytes := mf.bytes()
			raw := unsafe { tos(bytes.data, bytes.len) }
			if raw.contains('gpu_buf_scope_sim_multistep') {
				cleaned := rca_strip_c_bytes(bytes, false)
				mf.close()
				if rca_has_sim_multistep_ge20(cleaned) {
					return true
				}
				continue
			}
			mf.close()
		}
		return false
	})
	mut has_sim20 := false
	for fl in sim_flags {
		if fl {
			has_sim20 = true
			break
		}
	}
	if !has_sim20 {
		eprintln('FAIL [arena_bounded_reusable_chunks] lacks >=20-step gpu_buf_scope_sim_multistep test')
		failed = true
	}
	gpu_tests := rca_list_files_recursive_matching(diff_dir, '_gpu_test.v')
	cuda_flags := corpus.parallel_map[bool](gpu_tests, fn (chunk []string) bool {
		for f in chunk {
			mut mf := corpus.open_mapped_file(f) or { continue }
			bytes := mf.bytes()
			raw := unsafe { tos(bytes.data, bytes.len) }
			if raw.contains('test_gpu_buf_scope_multistep_real_cuda') {
				cleaned := rca_strip_c_bytes(bytes, false)
				mf.close()
				if rca_has_word(cleaned, 'test_gpu_buf_scope_multistep_real_cuda') {
					return true
				}
				continue
			}
			mf.close()
		}
		return false
	})
	mut has_real_cuda := false
	for fl in cuda_flags {
		if fl {
			has_real_cuda = true
			break
		}
	}
	if !has_real_cuda {
		eprintln('FAIL [arena_bounded_reusable_chunks] src/diffusion/*_gpu_test.v lacks test_gpu_buf_scope_multistep_real_cuda')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [arena_bounded_reusable_chunks]')
	return true
}

// Check B: preproc_readiness_contract
fn rca_check_b_preproc_readiness(mut cache RcaRepoCache) bool {
	srv_dir := '${cache.root}/src/server/prompt_assist'
	srv_files := rca_list_dir_matching(srv_dir, 'image_prompt_assist', '.v', '_test.v')
	if srv_files.len == 0 {
		eprintln('FAIL [preproc_readiness_contract] no non-test src/server/image_prompt_assist*.v files found')
		return false
	}
	prefix := cache.root + '/'
	mut sb := strings.new_builder(8192)
	for f in srv_files {
		rel := if f.starts_with(prefix) { f[prefix.len..] } else { f }
		if c := cache.get_c(rel) {
			sb.write_string(c)
			sb.write_u8(`\n`)
		}
	}
	srv_clean := sb.str()
	mut failed := false
	for tok in ['all_preprocessors', 'needs_neural_weights', 'ready_preprocessors'] {
		if !rca_has_word(srv_clean, tok) {
			eprintln("FAIL [preproc_readiness_contract] server image_prompt_assist*.v missing '${tok}'")
			failed = true
		}
	}
	if srv_exempt := rca_extract_fn(srv_clean, 'controlnet_required_neural_preproc', false) {
		for tok in ['union', 'fun', 'promax'] {
			if !rca_has_word(srv_exempt, tok) {
				eprintln("FAIL [preproc_readiness_contract] server controlnet_required_neural_preproc missing universal CN exemption '${tok}'")
				failed = true
			}
		}
	} else {
		eprintln('FAIL [preproc_readiness_contract] server missing controlnet_required_neural_preproc function')
		failed = true
	}
	js_clean := cache.get_c('web/admin.js') or {
		eprintln('FAIL [preproc_readiness_contract] missing ${cache.root}/web/admin.js')
		return false
	}
	for tok in ['imgStudioPreprocIsReady', 'needs_neural_weights'] {
		if !rca_has_word(js_clean, tok) {
			eprintln("FAIL [preproc_readiness_contract] web/admin.js missing '${tok}'")
			failed = true
		}
	}
	if mut js_exempt := rca_extract_fn(js_clean, 'imgStudioCnImpliedPreproc', true) {
		if rca_has_call(js_exempt, 'imgStudioIsUniversalCn') {
			if univ := rca_extract_fn(js_clean, 'imgStudioIsUniversalCn', true) {
				js_exempt = univ
			}
		}
		for tok in ['union', 'fun', 'promax'] {
			if !rca_has_word(js_exempt, tok) {
				eprintln("FAIL [preproc_readiness_contract] web/admin.js imgStudioCnImpliedPreproc missing universal CN exemption '${tok}'")
				failed = true
			}
		}
	} else {
		eprintln('FAIL [preproc_readiness_contract] web/admin.js missing imgStudioCnImpliedPreproc function')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [preproc_readiness_contract]')
	return true
}

fn rca_check_dead_enum_plan(plan_clean string) bool {
	mut failed := false
	for line in plan_clean.split('\n') {
		for dead in ['latent_nothing', 'cfg_rescale'] {
			if !line.contains(dead) {
				continue
			}
			// 1. \{\s*['"](latent_nothing|cfg_rescale)['"]
			for q in ["'", '"'] {
				quoted := '${q}${dead}${q}'
				mut pos := 0
				for pos < line.len {
					idx := line.index_after_(quoted, pos)
					if idx < 0 {
						break
					}
					mut b := idx - 1
					for b >= 0 && rca_is_ws(line[b]) {
						b--
					}
					if b >= 0 && line[b] == `{` {
						eprintln('FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v emits dead enum in match output arm')
						failed = true
					}
					if b >= 0 {
						// (return|:=|=|<<)
						is_op := (b >= 5 && line[b - 5..b + 1] == 'return'
							&& (b - 5 == 0 || !corpus.is_ident_char(line[b - 6])))
							|| (b >= 1 && line[b - 1..b + 1] == ':=')
							|| (b >= 1 && line[b - 1..b + 1] == '<<')
							|| (line[b] == `=` && (b == 0 || (line[b - 1] != `=` && line[b - 1] != `!`)))
						if is_op {
							eprintln("FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v returns or assigns dead enum 'latent_nothing'/'cfg_rescale'")
							failed = true
						}
					}
					// ['"](latent_nothing|cfg_rescale)['"][^\{\}]*\{\s*(raw|raw_fill|g|gm)\s*\}
					after := line[idx + quoted.len..]
					if ob := after.index('{') {
						if !after[..ob].contains('}') {
							cb := after.index_after_('}', ob + 1)
							if cb >= 0 {
								inner := after[ob + 1..cb].trim_space()
								if inner == 'raw' || inner == 'raw_fill' || inner == 'g'
									|| inner == 'gm' {
									eprintln("FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v passes through dead enum 'latent_nothing'/'cfg_rescale'")
									failed = true
								}
							}
						}
					}
					pos = idx + 1
				}
			}
		}
		if line.contains('"inpaint_fill"') && line.contains('"latent_nothing"') {
			if rca_json_kv_matches(line, 'inpaint_fill', 'latent_nothing') {
				eprintln('FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v emits dead "inpaint_fill":"latent_nothing"')
				failed = true
			}
		}
		if line.contains('"guidance_mode"') {
			if rca_json_kv_matches(line, 'guidance_mode', 'standard')
				|| rca_json_kv_matches(line, 'guidance_mode', 'cfg_rescale') {
				eprintln('FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v emits dead "guidance_mode":"standard"/"cfg_rescale"')
				failed = true
			}
		}
	}
	return failed
}

fn rca_json_kv_matches(text string, key string, val string) bool {
	kpat := '"${key}"'
	vpat := '"${val}"'
	mut pos := 0
	for pos < text.len {
		idx := text.index_after_(kpat, pos)
		if idx < 0 {
			return false
		}
		mut k := idx + kpat.len
		for k < text.len && rca_is_ws(text[k]) {
			k++
		}
		if k < text.len && text[k] == `:` {
			k++
			for k < text.len && rca_is_ws(text[k]) {
				k++
			}
			if rca_starts_at(text, k, vpat) {
				return true
			}
		}
		pos = idx + 1
	}
	return false
}

fn rca_feather_clamp_ok(text string) bool {
	mut found_start := false
	mut acc := strings.new_builder(256)
	mut n_lines := 0
	for line in text.split('\n') {
		if !found_start {
			if idx := line.index('feather') {
				mut k := idx + 7
				for k < line.len && rca_is_blank(line[k]) {
					k++
				}
				if rca_starts_at(line, k, ':=') {
					k += 2
					for k < line.len && rca_is_blank(line[k]) {
						k++
					}
					if rca_starts_at(line, k, 'clamp_int(') {
						found_start = true
					}
				}
			}
		}
		if found_start {
			acc.write_u8(` `)
			acc.write_string(line)
			if line.contains(')') {
				s := acc.str()
				if rca_has_clamp_0_32(s) {
					return true
				}
			}
			n_lines++
			if n_lines > 12 {
				return false
			}
		}
	}
	return false
}

fn rca_has_clamp_0_32(s string) bool {
	mut pos := 0
	for pos < s.len {
		idx := s.index_after_(',', pos)
		if idx < 0 {
			return false
		}
		mut k := idx + 1
		for k < s.len && rca_is_blank(s[k]) {
			k++
		}
		if k < s.len && s[k] == `0` {
			k++
			if k < s.len && s[k] == `,` {
				k++
				for k < s.len && rca_is_blank(s[k]) {
					k++
				}
				if rca_starts_at(s, k, '32') {
					k += 2
					for k < s.len && rca_is_blank(s[k]) {
						k++
					}
					if k < s.len && s[k] == `)` {
						return true
					}
				}
			}
		}
		pos = idx + 1
	}
	return false
}

fn rca_extract_norm_guidance(js_clean string) string {
	mut out := strings.new_builder(256)
	mut active := false
	for line in js_clean.split('\n') {
		if !active {
			if rca_line_has_const_assign(line, 'normGuidanceMode') {
				active = true
			}
		}
		if active {
			out.write_string(line)
			out.write_u8(`\n`)
			if line.trim_left(' \t').starts_with('};') {
				break
			}
		}
	}
	return out.str()
}

// Check C: cross_surface_enum_parity
fn rca_check_c_enum_parity(mut cache RcaRepoCache) bool {
	plan_clean := cache.get_c('src/server/prompt_assist/image_prompt_assist_plan.v') or {
		eprintln('FAIL [cross_surface_enum_parity] missing ${cache.root}/src/server/prompt_assist/image_prompt_assist_plan.v')
		return false
	}
	html_clean := cache.get_html('web/admin.html') or {
		eprintln('FAIL [cross_surface_enum_parity] missing ${cache.root}/web/admin.html')
		return false
	}
	js_clean := cache.get_c('web/admin.js') or {
		eprintln('FAIL [cross_surface_enum_parity] missing ${cache.root}/web/admin.js')
		return false
	}
	mut failed := rca_check_dead_enum_plan(plan_clean)
	if !plan_clean.contains("'fill_blur'") && !plan_clean.contains('"fill_blur"') {
		eprintln("FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v missing 'fill_blur'")
		failed = true
	}
	if !plan_clean.contains("'nag'") && !plan_clean.contains('"nag"') {
		eprintln("FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v missing 'nag'")
		failed = true
	}
	if !html_clean.contains('<option value="fill_blur">') {
		eprintln('FAIL [cross_surface_enum_parity] web/admin.html missing <option value="fill_blur">')
		failed = true
	}
	if !html_clean.contains('<option value="nag">') {
		eprintln('FAIL [cross_surface_enum_parity] web/admin.html missing <option value="nag">')
		failed = true
	}
	if !rca_feather_clamp_ok(plan_clean) {
		eprintln('FAIL [cross_surface_enum_parity] image_prompt_assist_plan.v missing feather clamp to 32 (, 0, 32)')
		failed = true
	}
	norm_gm := rca_extract_norm_guidance(js_clean)
	if norm_gm.len == 0 || !rca_has_word(norm_gm, 'cfg_rescale')
		|| !rca_has_word(norm_gm, 'cfg_zero') {
		eprintln('FAIL [cross_surface_enum_parity] web/admin.js normGuidanceMode must map cfg_rescale and cfg_zero')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [cross_surface_enum_parity]')
	return true
}

// Check D: local_cuda_test_enforced
fn rca_check_d_local_cuda(mut cache RcaRepoCache) bool {
	mut fv_clean := cache.get_sh('scripts/fast_verify.sh') or {
		eprintln('FAIL [local_cuda_test_enforced] missing ${cache.root}/scripts/fast_verify.sh')
		return false
	}
	if helpers := cache.get_sh('scripts/lib/verify_cov/fast_verify_helpers.sh') {
		fv_clean = fv_clean + '\n' + helpers
	}
	if lanes := cache.get_sh('scripts/lib/verify_cov/fast_verify_lanes.sh') {
		fv_clean = fv_clean + '\n' + lanes
	}
	joined := rca_join_sh_continuations(fv_clean)
	mut has_ld_cuda := false
	for line in joined.split('\n') {
		if line.contains('LD_PRELOAD=') && rca_has_spaced_pair(line, '-d', 'cuda') {
			has_ld_cuda = true
			break
		}
	}
	mut failed := false
	if !has_ld_cuda {
		eprintln("FAIL [local_cuda_test_enforced] fast_verify.sh missing active line with LD_PRELOAD and '-d cuda'")
		failed = true
	}
	if !joined.contains('refusing silent CPU fallback') {
		eprintln('FAIL [local_cuda_test_enforced] fast_verify.sh missing fail-closed missing-local-CUDA-lib guard')
		failed = true
	}
	if !joined.contains('nvidia-smi') {
		eprintln('FAIL [local_cuda_test_enforced] fast_verify.sh missing nvidia-smi local GPU detection')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [local_cuda_test_enforced]')
	return true
}

fn rca_extract_required_tests(fv_clean string) string {
	mut out := strings.new_builder(256)
	mut active := false
	for line in fv_clean.split('\n') {
		if !active && line.contains('required_tests=(') {
			active = true
		}
		if active {
			out.write_string(line)
			out.write_u8(`\n`)
			if line.contains(')') {
				break
			}
		}
	}
	return out.str()
}

fn rca_has_test_fn_decl(text string) bool {
	for line in text.split('\n') {
		if !line.starts_with('fn') || line.len <= 2 || !rca_is_ws(line[2]) {
			continue
		}
		rest := line[2..].trim_left(' \t')
		if !rest.starts_with('test_') {
			continue
		}
		mut k := 5
		for k < rest.len && corpus.is_ident_char(rest[k]) {
			k++
		}
		if k > 5 {
			for k < rest.len && rca_is_ws(rest[k]) {
				k++
			}
			if k < rest.len && rest[k] == `(` {
				return true
			}
		}
	}
	return false
}

fn rca_has_num_attn_heads_8(text string) bool {
	needle := 'num_attention_heads'
	mut pos := 0
	for pos < text.len {
		idx := text.index_after_(needle, pos)
		if idx < 0 {
			return false
		}
		mut k := idx + needle.len
		for k < text.len && rca_is_ws(text[k]) {
			k++
		}
		if k < text.len && text[k] == `:` {
			k++
			for k < text.len && rca_is_ws(text[k]) {
				k++
			}
			if k < text.len && text[k] == `8` && (k + 1 >= text.len || !corpus.is_digit(text[k + 1])) {
				return true
			}
		}
		pos = idx + 1
	}
	return false
}

// Check E: sd15_real_head_dim_gpu_parity
fn rca_check_e_sd15_head_dim(mut cache RcaRepoCache) bool {
	fv_clean := cache.get_sh('scripts/fast_verify.sh') or {
		eprintln('FAIL [sd15_real_head_dim_gpu_parity] missing ${cache.root}/scripts/fast_verify.sh')
		return false
	}
	req_block := rca_extract_required_tests(fv_clean)
	if req_block.len == 0 {
		eprintln('FAIL [sd15_real_head_dim_gpu_parity] required_tests array missing in ${cache.root}/scripts/fast_verify.sh')
		return false
	}
	diff_dir := '${cache.root}/src/diffusion'
	if !os.is_dir(diff_dir) {
		eprintln('FAIL [sd15_real_head_dim_gpu_parity] missing ${diff_dir}')
		return false
	}
	gpu_tests := rca_list_files_recursive_matching(diff_dir, '_gpu_test.v')
	prefix := cache.root + '/'
	mut candidates := []string{}
	for gt in gpu_tests {
		rel := if gt.starts_with(prefix) { gt[prefix.len..] } else { gt }
		if req_block.contains('"${rel}"') {
			candidates << gt
		}
	}
	flags := corpus.parallel_map[bool](candidates, fn (chunk []string) bool {
		for gt in chunk {
			mut mf := corpus.open_mapped_file(gt) or { continue }
			gt_clean := rca_strip_c_bytes(mf.bytes(), false)
			mf.close()
			if !rca_has_test_fn_decl(gt_clean) {
				continue
			}
			if rca_has_call(gt_clean, 'sd15_unet_config') {
				return true
			}
			if rca_has_num_attn_heads_8(gt_clean)
				&& (rca_has_word(gt_clean, '40') || rca_has_word(gt_clean, '80')
				|| rca_has_word(gt_clean, '160')) {
				return true
			}
		}
		return false
	})
	for fl in flags {
		if fl {
			println('PASS [sd15_real_head_dim_gpu_parity]')
			return true
		}
	}
	eprintln('FAIL [sd15_real_head_dim_gpu_parity] no src/diffusion/**/*_gpu_test.v in fast_verify.sh required_tests tests SD1.5 real head dims')
	return false
}

fn rca_has_target_dim_call(pre_crop string) bool {
	dims := ['stages[0].width', 'target_w', 'dst_w', 'out_w', 'req_w', 'plan_w', 'req.base.width']
	n := pre_crop.len
	mut i := 0
	for i < n {
		mut call_start := -1
		if rca_starts_at(pre_crop, i, 'normalize_init_image_rgb(') {
			call_start = i + 'normalize_init_image_rgb'.len
		} else if rca_starts_at(pre_crop, i, 'resize_') {
			mut j := i + 7
			for j < n && corpus.is_ident_char(pre_crop[j]) {
				j++
			}
			if j > i + 7 && j < n && pre_crop[j] == `(` {
				call_start = j
			}
		}
		if call_start >= 0 {
			mut depth := 0
			mut k := call_start
			for k < n {
				if pre_crop[k] == `(` {
					depth++
				} else if pre_crop[k] == `)` {
					depth--
					if depth == 0 {
						call_str := pre_crop[i..k + 1]
						for d in dims {
							if call_str.contains(d) {
								return true
							}
						}
						break
					}
				}
				k++
			}
			i = k + 1
			continue
		}
		i++
	}
	return false
}

// Check F: inpaint_full_res_target_dims
fn rca_check_f_inpaint_dims(mut cache RcaRepoCache) bool {
	eng_clean := cache.get_c('src/diffusion/engine/engine.v') or {
		eprintln('FAIL [inpaint_full_res_target_dims] missing ${cache.root}/src/diffusion/engine/engine.v')
		return false
	}
	eng_edit_clean := cache.get_c('src/diffusion/engine/engine_edit_helpers.v') or { '' }
	edit_body := rca_extract_fn(eng_clean, 'edit', false) or {
		rca_extract_fn(eng_edit_clean, 'edit', false) or {
			eprintln('FAIL [inpaint_full_res_target_dims] edit() not found in ${cache.root}/src/diffusion/engine/engine.v or engine_edit_helpers.v')
			return false
		}
	}
	crop_idx := edit_body.index('compute_inpaint_crop_box_aligned') or {
		eprintln('FAIL [inpaint_full_res_target_dims] edit() missing compute_inpaint_crop_box_aligned')
		return false
	}
	mut failed := false
	if !edit_body.contains('paste_feathered_crop') {
		eprintln('FAIL [inpaint_full_res_target_dims] edit() missing paste_feathered_crop')
		failed = true
	}
	pre_crop := edit_body[..crop_idx]
	if !rca_has_target_dim_call(pre_crop) {
		eprintln('FAIL [inpaint_full_res_target_dims] edit() does not resize/normalize init_px to target stage dims before crop_box')
		failed = true
	}
	if failed {
		return false
	}
	println('PASS [inpaint_full_res_target_dims]')
	return true
}

fn rca_core_preload_map(include_ext bool) map[string]u8 {
	mut m := map[string]u8{}
	m['src/diffusion/gpu_weights/gpu_runner.v'] = rca_mode_c
	m['src/diffusion/gpu_qwen/gpu_qwen_dit.v'] = rca_mode_c
	m['src/diffusion/engine/engine.v'] = rca_mode_c | rca_mode_raw
	m['src/diffusion/core/exl3_linear.v'] = rca_mode_c
	m['src/diffusion/engine/pipeline_qwen.v'] = rca_mode_c
	m['src/diffusion/core/types.v'] = rca_mode_c
	m['src/diffusion/preproc/preproc_runtime.v'] = rca_mode_c
	m['src/server/prompt_assist/image_prompt_assist.v'] = rca_mode_c
	m['src/server/prompt_assist/image_prompt_assist_plan.v'] = rca_mode_c
	m['src/server/prompt_assist/image_prompt_assist_compose.v'] = rca_mode_c
	m['web/admin.js'] = rca_mode_c
	m['web/admin.html'] = rca_mode_html
	m['scripts/fast_verify.sh'] = rca_mode_sh | rca_mode_hash
	m['scripts/lib/verify_cov/fast_verify_helpers.sh'] = rca_mode_sh
	if include_ext {
		rca_add_ext_preload_entries(mut m)
	}
	return m
}

pub fn run_escape_rca(repo_root string, force_ext bool, no_ext bool) int {
	clean_root := repo_root.trim_right('/')
	if !os.is_dir(clean_root) {
		eprintln('FATAL: repo directory not found: ${repo_root}')
		return 2
	}
	run_ext := !no_ext && (force_ext || os.is_file('${clean_root}/src/server/image_routes/image_api_ext.v'))
	mut cache := rca_preload_cache(clean_root, rca_core_preload_map(run_ext))
	if !rca_hydrate_modular_web(mut cache) {
		eprintln('VERDICT: RED (escape RCA gate failure)')
		return 1
	}
	mut rc := 0
	if !rca_check_a_arena(mut cache) {
		rc = 1
	}
	if !rca_check_b_preproc_readiness(mut cache) {
		rc = 1
	}
	if !rca_check_c_enum_parity(mut cache) {
		rc = 1
	}
	if !rca_check_d_local_cuda(mut cache) {
		rc = 1
	}
	if !rca_check_e_sd15_head_dim(mut cache) {
		rc = 1
	}
	if !rca_check_f_inpaint_dims(mut cache) {
		rc = 1
	}
	if !rca_check_g_pass_cap(mut cache) {
		rc = 1
	}
	if !rca_check_h_no_thinking(mut cache) {
		rc = 1
	}
	if !rca_check_i_chat_textarea(mut cache) {
		rc = 1
	}
	if !rca_check_j_compositional_refs(mut cache) {
		rc = 1
	}
	if !rca_check_k_robust_json(mut cache) {
		rc = 1
	}
	if !rca_check_l_ref_schema(mut cache) {
		rc = 1
	}
	if run_ext {
		if run_escape_rca_ext_with_cache(mut cache) != 0 {
			rc = 1
		}
	}
	if rc == 0 {
		println('VERDICT: GREEN (all 12 escape RCA gates + ext L/M/N passed)')
	} else {
		eprintln('VERDICT: RED (escape RCA gate failure)')
	}
	return rc
}
