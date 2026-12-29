// Scope: Behavioral tests for the dual-store Image Agent Skills Library (base, server, session).
// Targets: builtin_image_agent_skills, server CRUD/reload, fail-closed validation, HTTP routes, and 4 agent tools.
// Invariants: 13 read-only base skills, atomic persistence via ES_AGENT_SKILLS_PATH, zero host path leaks,
// fail-closed invalid slug/size/base-overwrite/base-delete rejections, and session/server scope isolation.
// Every test restores ES_AGENT_SKILLS_PATH and cleans up its isolated temp file on exit.
module integration

import config
import diffusion.core as diff_core
import diffusion.engine
import diffusion.imaging
import encoding.base64
import json2
import kv.core
import net.http
import os
import server.http as srv_http
import server.image_agent
import server.image_agent.critic
import server.image_routes
import server.infra
import server.security
import server.web_tools

fn ia_sk_exec_with_state(mut irh image_agent.ImageAgentRouteState, mut s image_agent.ImageAgentSession, tool_name string, args_json string, entry_epoch i64, req_id string, mut tool_ctx &web_tools.ServerToolContext) image_agent.ImageAgentToolOutcome {
	return image_agent.execute_agent_tool_call_with_state(mut irh, mut s, tool_name, args_json, entry_epoch, req_id, mut tool_ctx)
}

fn ia_sk_exec(mut s image_agent.ImageAgentSession, tool_name string, args_json string, entry_epoch i64, req_id string, mut tool_ctx &web_tools.ServerToolContext) image_agent.ImageAgentToolOutcome {
	mut irh := image_agent.ImageAgentRouteState{
		decode_selection_mask_fn: image_routes.decode_selection_mask_b64
		encode_selection_mask_fn: image_routes.encode_selection_mask_b64
	}
	return ia_sk_exec_with_state(mut irh, mut s, tool_name, args_json, entry_epoch, req_id, mut tool_ctx)
}

const skills_test_expected_base_ids = [
	'localized_masked_inpaint',
	'background_swap',
	'cleanup_and_tone_first',
	'geometry_and_alignment',
	'overlay_text_svg_last',
	'lora_controlnet_arch_match',
	'multi_pass_edit_decomp',
	'final_upscale_detail',
	'visual_qa_and_rollback',
	'seamless_compositing_and_blend',
	'layer_stack_management',
	'object_removal_and_cleanup',
	'sketch_to_photoreal',
]

fn skills_test_with_temp_store(tag string) (string, string) {
	old_env := os.getenv('ES_AGENT_SKILLS_PATH')
	tmp_dir := os.join_path(os.temp_dir(), 'esv_agent_skills_${tag}_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic('failed to create temp skills dir ${tmp_dir}: ${err}') }
	tmp_path := os.join_path(tmp_dir, 'skills.json')
	os.setenv('ES_AGENT_SKILLS_PATH', tmp_path, true)
	return old_env, tmp_path
}

fn skills_test_restore_store(old_env string, tmp_path string) {
	if old_env.len == 0 {
		os.unsetenv('ES_AGENT_SKILLS_PATH')
	} else {
		os.setenv('ES_AGENT_SKILLS_PATH', old_env, true)
	}
	os.rm(tmp_path) or {}
	tmp_dir := os.dir(tmp_path)
	if os.base(tmp_dir).starts_with('esv_agent_skills_') {
		os.rmdir_all(tmp_dir) or {}
	}
}

fn skills_test_new_handler(skills_path string) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:       'skills-test-model'
		max_seq_len:       4096
		chunk_size:        1024
		shared_chunk_size: 512
		page_size:         256
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		dry_run:    true
		skills_cfg: image_agent.AgentSkillsConfig{
			path: skills_path
		}
	})
	return cs, h
}

fn skills_test_req(method http.Method, url string, body string) http.Request {
	mut hdr := http.new_header()
	if body.len > 0 {
		hdr.set(.content_type, 'application/json')
	}
	return http.Request{
		method: method
		url:    url
		header: hdr
		data:   body
	}
}

fn skills_test_decode_obj(raw string) map[string]json2.Any {
	return infra.decode_json_object(raw) or { panic('expected JSON object, got: ${raw} (${err})') }
}

fn test_builtin_base_skills_and_server_crud_reload() {
	old_env, tmp_path := skills_test_with_temp_store('crud')
	defer {
		skills_test_restore_store(old_env, tmp_path)
	}

	// Verify all 13 built-in base skills are present with source == 'base'.
	base := image_agent.builtin_image_agent_skills()
	assert base.len == 13
	mut base_seen := map[string]bool{}
	mut base_by_id := map[string]image_agent.ImageAgentSkill{}
	for sk in base {
		assert sk.source == 'base'
		assert sk.title.len > 0
		assert sk.summary.len > 0
		assert sk.body.len > 0
		assert sk.tags.len > 0
		base_seen[sk.id] = true
		base_by_id[sk.id] = sk
	}
	for expected_id in skills_test_expected_base_ids {
		assert expected_id in base_seen, 'missing expected base skill: ${expected_id}'
	}

	// Verify key contracts in the 4 new editing-profile base skills and audited skills.
	for sk in base {
		assert !sk.body.contains('manage_history'), 'base skill ${sk.id} must not reference manage_history'
	}
	qa_sk := base_by_id['visual_qa_and_rollback']
	assert qa_sk.body.contains('is_noop') && qa_sk.body.contains('changed_outside_mask_pct')
	assert qa_sk.body.contains('inspect_result') && qa_sk.body.contains('diff_overlay=true')
	assert qa_sk.body.contains('control_studio(action="undo"|"redo")')
	assert qa_sk.body.contains('run_diffusion_edit(source_layer_id="base")')
	assert qa_sk.body.contains('clear_mask') && qa_sk.body.contains('sel.modify(mode="clear")')

	comp_sk := base_by_id['seamless_compositing_and_blend']
	assert comp_sk.body.contains('comp.refine_mask') && comp_sk.body.contains('comp.pyramid_blend')
	assert comp_sk.body.contains('comp.gradient_clone')
		&& comp_sk.body.contains('comp.freq_color_lock')
	assert comp_sk.body.contains('comp.over_linear') && comp_sk.body.contains('[0..1]')

	layer_sk := base_by_id['layer_stack_management']
	assert layer_sk.body.contains('run_layer_ops') && layer_sk.body.contains('stack.create')
	assert layer_sk.body.contains('stack.reorder') && layer_sk.body.contains('to_index')
	assert layer_sk.body.contains('stack.align') && layer_sk.body.contains('soft-light')
	assert layer_sk.body.contains('hard-light') && layer_sk.body.contains('luminosity')
	assert !layer_sk.body.contains('soft_light') && !layer_sk.body.contains('hard_light')
	assert layer_sk.body.contains('S1..Sn') && layer_sk.body.contains('L0..Ln')

	rem_sk := base_by_id['object_removal_and_cleanup']
	assert rem_sk.body.contains('clean.content_aware_fill') && rem_sk.body.contains('clean.spot_heal')
	assert rem_sk.body.contains('clean.freq_heal') && rem_sk.body.contains('mask.geodesic_feather')
	assert rem_sk.body.contains('sel.modify') && rem_sk.body.contains('clear_mask')
	assert rem_sk.body.contains('control_studio(action="undo")')
	assert rem_sk.body.contains('run_diffusion_edit(source_layer_id="base")')
	assert rem_sk.body.contains('diff_overlay=true') && rem_sk.body.contains('grid=true')

	assert base_by_id['cleanup_and_tone_first'].body.contains('clean.kuwahara')
	assert base_by_id['cleanup_and_tone_first'].body.contains('clean.median')
	assert base_by_id['cleanup_and_tone_first'].body.contains('clean.morph')
	assert base_by_id['geometry_and_alignment'].body.contains('xform.mesh_warp')
	assert base_by_id['geometry_and_alignment'].body.contains('xform.layout_crop')
	assert base_by_id['multi_pass_edit_decomp'].body.contains('batch(')
	assert base_by_id['multi_pass_edit_decomp'].body.contains('snapshot_save')
	assert base_by_id['visual_qa_and_rollback'].body.contains('snapshot_restore')
	assert base_by_id['visual_qa_and_rollback'].body.contains('grid=true')

	// Audited existing skills: no broken sel.modify expand mode; clarify set_controlnet UI-only scope.
	assert !base_by_id['localized_masked_inpaint'].body.contains('expand/feather')
	assert base_by_id['localized_masked_inpaint'].body.contains('sel.modify(mode="clear")')
	assert base_by_id['lora_controlnet_arch_match'].body.contains('updates both browser Studio UI controls and session overrides consumed by subsequent run_diffusion_edit calls')

	sketch_sk := base_by_id['sketch_to_photoreal']
	assert sketch_sk.body.contains('xform.crop')
	assert sketch_sk.body.contains('tone.scan_cleanup(mode="ink")')
	assert sketch_sk.body.contains('run_preprocessor_preview(preprocessor="lineart"|"scribble")')
	assert sketch_sk.body.contains('list_assets')
	assert sketch_sk.body.contains('guidance_end: 0.65..0.75')
	assert sketch_sk.body.contains('inspect_result(grid=true)')
	assert sketch_sk.body.contains('mask.geodesic_feather')
	assert sketch_sk.body.contains('inpaint_full_res: true')
	assert sketch_sk.tags.len == 10
	for tag in ['sketch', 'drawing', 'pencil', 'lineart', 'photoreal', 'photorealistic', 'scan',
		'render', 'fantasy', 'creature'] {
		assert tag in sketch_sk.tags, 'sketch_to_photoreal missing tag ${tag}'
	}
	sketch_hint := critic.suggest_agent_skills_hint('Convert this scanned pencil sketch of a fantasy creature into a photorealistic render',
		base)
	assert sketch_hint.contains('sketch_to_photoreal')

	// Verify agent_skills_prompt_summary emits concise `id: <1-line trigger>` entries.
	prompt_sum := critic.agent_skills_prompt_summary_base('')
	assert prompt_sum.contains('Skills (13)')
	assert prompt_sum.contains('read_skill(id=')
	for sk in base {
		assert prompt_sum.contains('- ${sk.id}: '), 'prompt summary missing trigger line for ${sk.id}'
	}

	// Initially server store is empty.
	mut sk_irh := image_agent.ImageAgentRouteState{
		skills_cfg: image_agent.AgentSkillsConfig{
			path: tmp_path
		}
	}
	assert image_agent.load_server_agent_skills(mut sk_irh).len == 0

	// Create a custom server skill.
	image_agent.save_server_agent_skill(mut sk_irh, image_agent.ImageAgentSkill{
		id:      'custom_portrait_polish'
		title:   'Portrait Polish'
		summary: 'Gentle skin tone cleanup before final sharpen.'
		body:    '1. Balance exposure.\n2. Apply subtle denoise.'
		tags:    ['portrait', 'polish', 'PORTRAIT']
		source:  'server'
	}) or { panic('create failed: ${err}') }
	assert os.is_file(tmp_path)

	// Reload from disk and verify normalization + deduplicated tags.
	loaded1 := image_agent.load_server_agent_skills(mut sk_irh)
	assert loaded1.len == 1
	assert loaded1[0].id == 'custom_portrait_polish'
	assert loaded1[0].source == 'server'
	assert loaded1[0].title == 'Portrait Polish'
	assert loaded1[0].tags == ['portrait', 'polish']

	// Update existing server skill and reload from disk.
	image_agent.save_server_agent_skill(mut sk_irh, image_agent.ImageAgentSkill{
		id:      'custom_portrait_polish'
		title:   'Portrait Polish v2'
		summary: 'Updated portrait cleanup workflow.'
		body:    '1. Balance white balance.\n2. Light sharpen.'
		tags:    ['portrait', 'sharpen']
		source:  'server'
	}) or { panic('update failed: ${err}') }
	loaded2 := image_agent.load_server_agent_skills(mut sk_irh)
	assert loaded2.len == 1
	assert loaded2[0].title == 'Portrait Polish v2'
	assert loaded2[0].body.contains('white balance')
	assert loaded2[0].tags == ['portrait', 'sharpen']

	// Delete custom server skill and confirm removal on reload.
	image_agent.delete_server_agent_skill(mut sk_irh, 'custom_portrait_polish') or { panic('delete failed: ${err}') }
	assert image_agent.load_server_agent_skills(mut sk_irh).len == 0
}

fn test_agent_skills_fail_closed_rejections() {
	old_env, tmp_path := skills_test_with_temp_store('reject')
	defer {
		skills_test_restore_store(old_env, tmp_path)
	}

	// Exact upper-bound slug (64 chars) and boundary chars ('a','z','0','9') are accepted; 65 chars and invalid slugs rejected fail-closed.
	assert image_agent.validate_agent_skill_id('a'.repeat(64))
	assert !image_agent.validate_agent_skill_id('a'.repeat(65))
	for edge_id in ['a', 'z', '0', '9', 'z9_a-0'] {
		assert image_agent.validate_agent_skill_id(edge_id), 'expected valid edge slug "${edge_id}"'
	}
	csv_sk := image_agent.parse_agent_skill_map(skills_test_decode_obj('{"id":"csv_tags_edge","title":"CSV","summary":"CSV tags","body":"Valid.","tags":"t1, , t2, , t3, , t4, , t5, , t6"}'),
		'server') or { panic('expected csv tags with empty gaps to succeed: ${err}') }
	assert csv_sk.tags == ['t1', 't2', 't3', 't4', 't5', 't6']
	mut sk_irh := image_agent.ImageAgentRouteState{
		skills_cfg: image_agent.AgentSkillsConfig{
			path: tmp_path
		}
	}
	for bad_id in ['Bad Slug!', '', 'has space', '-leading-dash', '_leading_under', 'a'.repeat(65)] {
		mut failed := false
		image_agent.save_server_agent_skill(mut sk_irh, image_agent.ImageAgentSkill{
			id:      bad_id
			title:   'Bad'
			summary: 'Bad id test'
			body:    'Valid body.'
			source:  'server'
		}) or { failed = true }
		assert failed, 'expected invalid slug "${bad_id}" to be rejected'
	}

	// Oversized body (> 8192 bytes) rejected fail-closed.
	mut body_failed := false
	image_agent.save_server_agent_skill(mut sk_irh, image_agent.ImageAgentSkill{
		id:      'oversized_skill'
		title:   'Oversized'
		summary: 'Too large'
		body:    'x'.repeat(8193)
		source:  'server'
	}) or { body_failed = true }
	assert body_failed, 'expected oversized body (>8192) to be rejected'

	// Overwriting any read-only base skill ID rejected fail-closed.
	for base_id in skills_test_expected_base_ids {
		mut ow_failed := false
		image_agent.save_server_agent_skill(mut sk_irh, image_agent.ImageAgentSkill{
			id:      base_id
			title:   'Overwrite Attempt'
			summary: 'Must fail'
			body:    'Must not overwrite base skill.'
			source:  'server'
		}) or { ow_failed = true }
		assert ow_failed, 'expected overwriting base skill "${base_id}" to fail'

		mut del_failed := false
		image_agent.delete_server_agent_skill(mut sk_irh, base_id) or { del_failed = true }
		assert del_failed, 'expected deleting base skill "${base_id}" to fail'
	}

	// Nothing should have been persisted to disk after all rejected operations.
	assert !os.is_file(tmp_path)
}

fn test_agent_skills_http_routes() {
	old_env, tmp_path := skills_test_with_temp_store('http')
	defer {
		skills_test_restore_store(old_env, tmp_path)
	}
	_, mut h := skills_test_new_handler(tmp_path)

	// POST valid custom skill -> 200
	r_post := h.handle(skills_test_req(.post, '/v1/image/agent/skills',
		'{"id":"http_grade","title":"HTTP Grade","summary":"Color grade flow.","body":"1. Curves. 2. Levels.","tags":["color","grade"]}'))
	assert r_post.status_code == 200, 'POST skill failed: ${r_post.status_code} ${r_post.body}'
	post_obj := skills_test_decode_obj(r_post.body)
	assert (post_obj['ok'] or { json2.Any(false) }).bool() == true

	// POST malformed JSON -> 400
	r_bad_json := h.handle(skills_test_req(.post, '/v1/image/agent/skills', '{not-json'))
	assert r_bad_json.status_code == 400
	assert r_bad_json.body.contains('invalid_json')

	// POST base skill ID -> 400
	r_base_post := h.handle(skills_test_req(.post, '/v1/image/agent/skills',
		'{"id":"background_swap","title":"Hack","summary":"Nope","body":"Nope"}'))
	assert r_base_post.status_code == 400
	assert r_base_post.body.contains('readonly_base_skill')

	// GET /v1/image/agent/skills -> 200 with all 13 base skills + saved server skill.
	r_get := h.handle(skills_test_req(.get, '/v1/image/agent/skills', ''))
	assert r_get.status_code == 200
	get_obj := skills_test_decode_obj(r_get.body)
	skills_arr := (get_obj['skills'] or { json2.Any([]json2.Any{}) }).as_array()
	mut base_count := 0
	mut found_server := false
	for item in skills_arr {
		m := item.as_map()
		src := (m['source'] or { json2.Any('') }).str()
		id := (m['id'] or { json2.Any('') }).str()
		if src == 'base' {
			base_count++
		}
		if id == 'http_grade' && src == 'server' {
			found_server = true
		}
	}
	assert base_count == 13, 'expected 13 base skills, got ${base_count}'
	assert found_server, 'expected saved server skill http_grade in GET response'

	// DELETE base skill ID -> 400
	r_del_base := h.handle(skills_test_req(.delete, '/v1/image/agent/skills/background_swap',
		''))
	assert r_del_base.status_code == 400
	assert r_del_base.body.contains('readonly_base_skill')

	// DELETE custom skill -> 200
	r_del_ok := h.handle(skills_test_req(.delete, '/v1/image/agent/skills/http_grade',
		''))
	assert r_del_ok.status_code == 200
	assert r_del_ok.body.contains('"deleted":true')
	mut sk_irh := image_agent.ImageAgentRouteState{
		skills_cfg: image_agent.AgentSkillsConfig{
			path: tmp_path
		}
	}
	assert image_agent.load_server_agent_skills(mut sk_irh).len == 0
}

fn test_agent_skills_tools_via_executor() {
	old_env, tmp_path := skills_test_with_temp_store('tools')
	defer {
		skills_test_restore_store(old_env, tmp_path)
	}
	mut sk_irh := image_agent.ImageAgentRouteState{
		skills_cfg: image_agent.AgentSkillsConfig{
			path: tmp_path
		}
	}
	// Pre-seed one server skill.
	image_agent.save_server_agent_skill(mut sk_irh, image_agent.ImageAgentSkill{
		id:      'srv_seed_skill'
		title:   'Server Seed'
		summary: 'Persisted server skill.'
		body:    'Server skill body content.'
		tags:    ['server', 'seed']
		source:  'server'
	}) or { panic(err) }

	mut sess := image_agent.ImageAgentSession{
		session_id:         'skills-exec-test'
		client_skills_json: '[{"id":"sess_seed_skill","title":"Session Seed","summary":"Session skill.","body":"Session body content.","tags":["session"],"source":"session"}]'
	}
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)

	// 1. list_skills sees base (13) + server (1) + session (1) = 15.
	ls := ia_sk_exec_with_state(mut sk_irh, mut sess, 'list_skills', '{}', epoch, 'req-ls', mut
		nil_ctx)
	assert ls.ok
	ls_obj := skills_test_decode_obj(ls.result_json)
	assert (ls_obj['count'] or { json2.Any(0) }).int() == 15
	assert ls.result_json.contains('localized_masked_inpaint')
	assert ls.result_json.contains('srv_seed_skill')
	assert ls.result_json.contains('sess_seed_skill')

	// 2. read_skill returns full body; missing ID fails closed.
	rs := ia_sk_exec_with_state(mut sk_irh, mut sess, 'read_skill', '{"id":"srv_seed_skill"}',
		epoch, 'req-rs', mut nil_ctx)
	assert rs.ok
	assert rs.result_json.contains('Server skill body content.')
	rs_miss := ia_sk_exec_with_state(mut sk_irh, mut sess, 'read_skill', '{"id":"does_not_exist"}',
		epoch, 'req-rs-miss', mut nil_ctx)
	assert !rs_miss.ok && rs_miss.error_code == 'skill_not_found'
		&& rs_miss.result_json.contains('"available_ids"')

	// 3a. save_skill scope="session" emits ui_action_json and does NOT write to server file.
	ss_sess := ia_sk_exec_with_state(mut sk_irh, mut sess, 'save_skill',
		'{"id":"temp_session_skill","title":"Temp Session","summary":"Client only","body":"Run tone first.","tags":["session"],"scope":"session"}',
		epoch, 'req-ss-sess', mut nil_ctx)
	assert ss_sess.ok
	assert ss_sess.ui_action_json.contains('"action":"save_skill"')
	assert ss_sess.ui_action_json.contains('temp_session_skill')
	assert image_agent.load_server_agent_skills(mut sk_irh).len == 1, 'session save must not write to server store'

	// 3b. save_skill scope="server" is rejected from agent tool executor (admin HTTP API only).
	ss_srv := ia_sk_exec_with_state(mut sk_irh, mut sess, 'save_skill',
		'{"id":"saved_srv_skill","title":"Saved Server","summary":"Server persisted","body":"Persisted steps.","tags":["server"],"scope":"server"}',
		epoch, 'req-ss-srv', mut nil_ctx)
	assert !ss_srv.ok
	assert ss_srv.error_code == 'forbidden_skill_scope'
	assert ss_srv.ui_action_json == ''
	assert image_agent.load_server_agent_skills(mut sk_irh).len == 1, 'forbidden server save must not write to server store'

	// 4a. delete_skill scope="session" emits ui_action_json.
	ds_sess := ia_sk_exec_with_state(mut sk_irh, mut sess, 'delete_skill',
		'{"id":"temp_session_skill","scope":"session"}', epoch, 'req-ds-sess', mut nil_ctx)
	assert ds_sess.ok
	assert ds_sess.ui_action_json.contains('"action":"delete_skill"')
	assert ds_sess.ui_action_json.contains('temp_session_skill')

	// 4b. delete_skill scope="server" is rejected from agent tool executor (admin HTTP API only).
	ds_srv := ia_sk_exec_with_state(mut sk_irh, mut sess, 'delete_skill',
		'{"id":"srv_seed_skill","scope":"server"}', epoch, 'req-ds-srv', mut nil_ctx)
	assert !ds_srv.ok
	assert ds_srv.error_code == 'forbidden_skill_scope'
	assert image_agent.load_server_agent_skills(mut sk_irh).len == 1

	// 4c. delete_skill refuses deleting a read-only base skill.
	ds_base := ia_sk_exec_with_state(mut sk_irh, mut sess, 'delete_skill',
		'{"id":"localized_masked_inpaint","scope":"session"}', epoch, 'req-ds-base', mut
		nil_ctx)
	assert !ds_base.ok && ds_base.error_code == 'readonly_base_skill'
}

fn test_parse_agent_chat_history_coalesces_consecutive_roles() {
	long_a := 'a'.repeat(image_agent.image_agent_max_history_item_chars - 10)
	raw := '{"chat_history":[{"role":"assistant","content":"first"},{"role":"assistant","content":"second"},{"role":"user","content":"${long_a}"},{"role":"user","content":"tail_overflow_text"}]}'
	m := json2.decode[json2.Any](raw) or { panic(err) }.as_map()
	got := image_agent.parse_agent_chat_history(m)
	assert got.len == 2
	assert got[0].role == 'assistant'
	assert got[0].content == 'first\n\nsecond'
	assert got[1].role == 'user'
	assert got[1].content.len == image_agent.image_agent_max_history_item_chars
	assert got[1].content.starts_with(long_a)
	assert got[1].content.contains('\n\ntail_o')

	mut msgs := [
		image_agent.ImageAgentMessage{
			role:    'assistant'
			content: 'done'
		},
		image_agent.ImageAgentMessage{
			role:    'user'
			content: 'old user'
		},
	]
	incoming_img := image_agent.ImageAgentAttachment{
		b64:   'iVBORw0KGgo='
		label: 'Current canvas:'
	}
	image_agent.append_agent_user_message(mut msgs, 'new user', [incoming_img])
	assert msgs.len == 2
	assert msgs[0].role == 'assistant'
	assert msgs[1].role == 'user'
	assert msgs[1].content == 'old user\n\nnew user'
	assert msgs[1].images.len == 1
	assert msgs[1].images[0].b64 == 'iVBORw0KGgo='
}

fn test_setup_only_agent_tools_emit_next_step() {
	assert image_agent.is_setup_only_agent_tool('run_selection_mask')
	assert image_agent.is_setup_only_agent_tool('run_preprocessor_preview')
	assert image_agent.is_setup_only_agent_tool('control_studio')
	assert !image_agent.is_setup_only_agent_tool('run_diffusion_edit')
	assert !image_agent.is_setup_only_agent_tool('run_deterministic_ops')
	assert !image_agent.is_setup_only_agent_tool('inspect_result')

	mut rgba := []u8{len: 64 * 64 * 4, init: u8(255)}
	enc_png := imaging.encode_image(rgba, 64, 64, 4, .png, 90, 0) or { panic(err) }
	mut sess := &image_agent.ImageAgentSession{
		session_id:     'setup-next-step'
		base_image_b64: base64.encode(enc_png.data)
		base_rgba:      rgba
		base_width:     64
		base_height:    64
	}
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)

	cs_set := ia_sk_exec(mut sess, 'control_studio',
		'{"action":"set_params","params":{"steps":12}}', epoch, 'req-cs-set', mut nil_ctx)
	assert cs_set.ok && cs_set.result_json.contains('"next_step"')
	cs_other := ia_sk_exec(mut sess, 'control_studio',
		'{"action":"flatten"}', epoch, 'req-cs-oth', mut nil_ctx)
	assert cs_other.ok && !cs_other.result_json.contains('"next_step"')

	sel := ia_sk_exec(mut sess, 'run_selection_mask',
		'{"ops":[{"op":"sel.shape","shape":"rect","x":0.1,"y":0.1,"w":0.5,"h":0.5}]}', epoch,
		'req-sel-ns', mut nil_ctx)
	assert sel.ok && sel.result_json.contains('"next_step"')

	mut st := &image_routes.ImageServerState{}
	st.mu.@lock()
	old_eng := st.engine
	old_enabled := st.enabled
	st.mu.unlock()
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	image_routes.configure_image_engine_with_opts(mut st, mut eng, image_routes.ImageWatchdogOptions{})
	defer {
		st.mu.@lock()
		st.engine = old_eng
		st.enabled = old_enabled
		image_routes.update_image_health_snapshot_locked(st)
		image_routes.update_image_catalog_snapshot_locked(st)
		st.mu.unlock()
	}
	mut pre_irh := &image_routes.ImageRoutesHandler{
		image_state: st
	}
	mut pre_agent := image_agent.ImageAgentRouteState{
		decode_selection_mask_fn: image_routes.decode_selection_mask_b64
		encode_selection_mask_fn: image_routes.encode_selection_mask_b64
		preprocess_image_fn:      fn [mut pre_irh] (img_b64 string, kind diff_core.PreprocessorKind, params diff_core.PreprocParams, entry_epoch i64) !([]u8, string, string) {
			if pre_irh.image_state == unsafe { nil } || pre_irh.image_state.engine == unsafe { nil } {
				return []u8{}, 'image_engine_unavailable', 'image_engine_unavailable'
			}
			if image_routes.get_image_interrupt_epoch(mut pre_irh) != entry_epoch {
				return []u8{}, 'cancelled', 'cancelled before preprocess'
			}
			mut st_ref := pre_irh.image_state
			st_ref.mu.@lock()
			defer {
				st_ref.mu.unlock()
			}
			enc := st_ref.engine.preprocess_image(img_b64, kind, params) or {
				image_routes.update_image_health_snapshot_locked(st_ref)
				return err
			}
			image_routes.update_image_health_snapshot_locked(st_ref)
			return enc.data, '', ''
		}
	}
	pre_epoch := image_routes.get_image_interrupt_epoch(mut pre_irh)
	pre := ia_sk_exec_with_state(mut pre_agent, mut sess, 'run_preprocessor_preview',
		'{"preprocessor":"canny","low_thresh":0.1,"high_thresh":0.3}', pre_epoch, 'req-pre-ns', mut
		nil_ctx)
	assert pre.ok && pre.result_json.contains('"next_step"')
}

fn test_agent_skills_dir_sha256_integrity_gate() {
	old_env, tmp_path := skills_test_with_temp_store('sha_gate')
	defer {
		skills_test_restore_store(old_env, tmp_path)
	}
	mut sk_irh := image_agent.ImageAgentRouteState{
		skills_cfg: image_agent.AgentSkillsConfig{
			path: tmp_path
		}
	}
	image_agent.save_server_agent_skill(mut sk_irh, image_agent.ImageAgentSkill{
		id:      'integrity_checked_skill'
		title:   'Integrity Check'
		summary: 'Verifies ES_AGENT_SKILLS_DIR_SHA256.'
		body:    '1. Verify manifest.'
		tags:    ['integrity']
		source:  'server'
	}) or { panic(err) }
	dir_sha := security.compute_dir_sha256_manifest(os.dir(tmp_path)) or { panic(err) }
	sk_irh.skills_cfg = image_agent.AgentSkillsConfig{
		path:       tmp_path
		dir_sha256: dir_sha
	}
	assert image_agent.load_server_agent_skills(mut sk_irh).len == 1
	sk_irh.skills_cfg = image_agent.AgentSkillsConfig{
		path:       tmp_path
		dir_sha256: '0'.repeat(64)
	}
	assert image_agent.load_server_agent_skills(mut sk_irh).len == 0
}
