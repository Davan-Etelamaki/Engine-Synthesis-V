// Dual-store Image Agent Skills Library (read-only built-in base skills +
// server-persisted JSON store + browser sessionStorage client_skills).
// Atomic .tmp + fsync + rename persistence; zero raw host paths in HTTP responses.
module image_agent
import server.image_agent.critic
import server.infra
import server.wire

import json2
import net.http
import os
import sync
import sys
import time

const image_agent_max_custom_skills = critic.image_agent_max_custom_skills
const image_agent_max_skill_title_chars = critic.image_agent_max_skill_title_chars
const image_agent_max_skill_summary_chars = critic.image_agent_max_skill_summary_chars
const image_agent_max_skill_body_chars = critic.image_agent_max_skill_body_chars
const image_agent_max_skill_tags = critic.image_agent_max_skill_tags
const image_agent_max_skill_tag_chars = critic.image_agent_max_skill_tag_chars
const image_agent_max_skills_file_bytes = critic.image_agent_max_skills_file_bytes

pub type ImageAgentSkill = critic.ImageAgentSkill

@[heap]
pub struct ImageAgentSkillsLock {
mut:
	mu sync.Mutex
}

pub fn new_image_agent_skills_lock() &ImageAgentSkillsLock {
	return &ImageAgentSkillsLock{}
}

pub fn builtin_image_agent_skills() []ImageAgentSkill {
	return critic.builtin_image_agent_skills()
}

fn is_base_agent_skill_id(id string) bool {
	return critic.is_base_agent_skill_id(id)
}

pub fn validate_agent_skill_id(id string) bool {
	return critic.validate_agent_skill_id(id)
}

fn truncate_utf8_safe(raw string, max_chars int) string {
	return critic.truncate_utf8_safe(raw, max_chars)
}

fn validate_and_normalize_skill(sk ImageAgentSkill, forced_source string) !ImageAgentSkill {
	return critic.validate_and_normalize_skill(sk, forced_source)
}

pub fn agent_skills_store_path_with_cfg(cfg AgentSkillsConfig) string {
	env_path := cfg.path.trim_space()
	if env_path.len > 0 {
		return env_path
	}
	base := if cfg.home_dir.trim_space().len > 0 { cfg.home_dir.trim_space() } else { os.home_dir() }
	return os.join_path(base, '.config', 'engine-synthesis', 'agent_skills.json')
}

fn image_agent_skill_to_json(sk ImageAgentSkill) string {
	return critic.image_agent_skill_to_json(sk)
}

fn image_agent_skill_summary_json(sk ImageAgentSkill) string {
	return critic.image_agent_skill_summary_json(sk)
}

fn image_agent_skills_list_to_json(skills []ImageAgentSkill) string {
	return critic.image_agent_skills_list_to_json(skills)
}

pub fn parse_agent_skill_map(m map[string]json2.Any, forced_source string) !ImageAgentSkill {
	return critic.parse_agent_skill_map(m, forced_source)
}

fn parse_skills_json_array(raw string, forced_source string) []ImageAgentSkill {
	return critic.parse_skills_json_array(raw, forced_source)
}

fn parse_client_skills_json(raw string) []ImageAgentSkill {
	return critic.parse_client_skills_json(raw)
}

fn load_server_agent_skills_unlocked_with_cfg(cfg AgentSkillsConfig) []ImageAgentSkill {
	path := agent_skills_store_path_with_cfg(cfg)
	if !os.is_file(path) {
		return []ImageAgentSkill{}
	}
	expected_dir_sha := cfg.dir_sha256.trim_space()
	if expected_dir_sha.len > 0 {
		infra.verify_dir_sha256_manifest(os.dir(path), expected_dir_sha) or {
			eprintln('[image-agent-skills] err=dir_integrity_failed')
			return []ImageAgentSkill{}
		}
	}
	if os.file_size(path) > image_agent_max_skills_file_bytes {
		return []ImageAgentSkill{}
	}
	raw := os.read_file(path) or { return []ImageAgentSkill{} }
	return parse_skills_json_array(raw, 'server')
}

pub fn load_server_agent_skills(mut irh ImageAgentRouteState) []ImageAgentSkill {
	mut lk := irh.agent_skills_lk
	lk.mu.@lock()
	defer {
		lk.mu.unlock()
	}
	return load_server_agent_skills_unlocked_with_cfg(irh.skills_cfg)
}

fn write_server_agent_skills_atomic_unlocked(cfg AgentSkillsConfig, skills []ImageAgentSkill) ! {
	path := agent_skills_store_path_with_cfg(cfg)
	dir := os.dir(path)
	if !os.is_dir(dir) {
		os.mkdir_all(dir) or { return error('failed to create skills store directory') }
	}
	payload := '{"version":1,"skills":${image_agent_skills_list_to_json(skills)}}'
	tmp_path := '${path}.tmp.${os.getpid()}.${time.now().unix_milli()}'
	mut f := os.create(tmp_path) or { return error('failed to write temporary skills file') }
	f.write_string(payload) or {
		f.close()
		os.rm(tmp_path) or {}
		return error('failed to write temporary skills payload')
	}
	f.flush()
	if sys.fsync(f.fd) != 0 {
		f.close()
		os.rm(tmp_path) or {}
		return error('failed to fsync temporary skills file')
	}
	f.close()
	os.mv(tmp_path, path) or {
		os.rm(tmp_path) or {}
		return error('failed to atomically persist skills file')
	}
}

pub fn save_server_agent_skill(mut irh ImageAgentRouteState, sk ImageAgentSkill) ! {
	norm := validate_and_normalize_skill(sk, 'server')!
	if is_base_agent_skill_id(norm.id) {
		return error('cannot overwrite read-only base skill "${norm.id}"')
	}
	mut lk := irh.agent_skills_lk
	lk.mu.@lock()
	defer {
		lk.mu.unlock()
	}
	mut existing := load_server_agent_skills_unlocked_with_cfg(irh.skills_cfg)
	mut found := false
	for i, item in existing {
		if item.id == norm.id {
			existing[i] = norm
			found = true
			break
		}
	}
	if !found {
		if existing.len >= image_agent_max_custom_skills {
			return error('custom skills limit reached (max ${image_agent_max_custom_skills})')
		}
		existing << norm
	}
	write_server_agent_skills_atomic_unlocked(irh.skills_cfg, existing)!
}

pub fn delete_server_agent_skill(mut irh ImageAgentRouteState, id string) ! {
	clean := id.trim_space().to_lower()
	if !validate_agent_skill_id(clean) {
		return error('invalid skill id: must match ^[a-z0-9][a-z0-9_-]{0,63}$')
	}
	if is_base_agent_skill_id(clean) {
		return error('cannot delete read-only base skill "${clean}"')
	}
	mut lk := irh.agent_skills_lk
	lk.mu.@lock()
	defer {
		lk.mu.unlock()
	}
	mut existing := load_server_agent_skills_unlocked_with_cfg(irh.skills_cfg)
	mut next := []ImageAgentSkill{cap: existing.len}
	mut removed := false
	for item in existing {
		if item.id == clean {
			removed = true
			continue
		}
		next << item
	}
	if !removed {
		return error('skill "${clean}" not found in server store')
	}
	write_server_agent_skills_atomic_unlocked(irh.skills_cfg, next)!
}

fn merge_agent_skills(mut irh ImageAgentRouteState, client_skills []ImageAgentSkill) []ImageAgentSkill {
	mut out := builtin_image_agent_skills()
	mut base_ids := map[string]bool{}
	for sk in out {
		base_ids[sk.id] = true
	}
	mut idx_by_id := map[string]int{}
	for sk in load_server_agent_skills(mut irh) {
		idx_by_id[sk.id] = out.len
		out << sk
	}
	for sk in client_skills {
		if sk.id in base_ids {
			continue
		}
		if idx := idx_by_id[sk.id] {
			out[idx] = ImageAgentSkill{
				...sk
				source: 'session'
			}
			continue
		}
		idx_by_id[sk.id] = out.len
		out << ImageAgentSkill{
			...sk
			source: 'session'
		}
	}
	return out
}

pub fn agent_skills_prompt_summary_for(mut irh ImageAgentRouteState, client_skills_json string) string {
	client := parse_client_skills_json(client_skills_json)
	all := merge_agent_skills(mut irh, client)
	mut entries := []string{cap: all.len}
	for sk in all {
		raw_trigger := if sk.summary.trim_space().len > 0 {
			sk.summary
		} else {
			sk.title
		}
		flat := raw_trigger.replace('\r', ' ').replace('\n', ' ').trim_space()
		trigger := truncate_utf8_safe(flat, 120)
		entries << '${sk.id}: ${trigger}'
	}
	return 'Skills (${all.len}) — call read_skill(id="<id>") when relevant:\n- ${entries.join('\n- ')}\nUse list_skills to filter by tag/source; save_skill/delete_skill accept scope="session"|"server" (default "session").'
}

pub fn (mut irh ImageAgentRouteState) handle_image_agent_skills_list(req http.Request) http.Response {
	if req.method != .get {
		return infra.image_err_resp(.method_not_allowed, 'GET required on /v1/image/agent/skills',
			'method_not_allowed')
	}
	skills := merge_agent_skills(mut irh, []ImageAgentSkill{})
	return infra.image_json_resp(.ok, '{"ok":true,"skills":${image_agent_skills_list_to_json(skills)}}')
}

pub fn (mut irh ImageAgentRouteState) handle_image_agent_skills_save(req http.Request) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on /v1/image/agent/skills',
			'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	sk := parse_agent_skill_map(m, 'server') or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_skill')
	}
	if is_base_agent_skill_id(sk.id) {
		return infra.image_err_resp(.bad_request, 'cannot overwrite read-only base skill "${sk.id}"',
			'readonly_base_skill')
	}
	save_server_agent_skill(mut irh, sk) or {
		msg := err.msg()
		if msg.contains('limit reached') {
			return infra.image_err_resp(.bad_request, msg, 'skills_limit_reached')
		}
		if msg.contains('read-only base') {
			return infra.image_err_resp(.bad_request, msg, 'readonly_base_skill')
		}
		return infra.image_err_resp(.internal_server_error, 'failed to persist skill', 'skill_save_failed')
	}
	return infra.image_json_resp(.ok, '{"ok":true,"skill":${image_agent_skill_to_json(sk)}}')
}

pub fn (mut irh ImageAgentRouteState) handle_image_agent_skills_delete(req http.Request, id string) http.Response {
	if req.method != .delete {
		return infra.image_err_resp(.method_not_allowed, 'DELETE required on /v1/image/agent/skills/{id}',
			'method_not_allowed')
	}
	clean := id.trim_space().to_lower()
	if !validate_agent_skill_id(clean) {
		return infra.image_err_resp(.bad_request, 'invalid skill id: must match ^[a-z0-9][a-z0-9_-]{0,63}$',
			'invalid_skill_id')
	}
	if is_base_agent_skill_id(clean) {
		return infra.image_err_resp(.bad_request, 'cannot delete read-only base skill "${clean}"',
			'readonly_base_skill')
	}
	delete_server_agent_skill(mut irh, clean) or {
		msg := err.msg()
		if msg.contains('not found') {
			return infra.image_err_resp(.not_found, msg, 'skill_not_found')
		}
		if msg.contains('read-only base') {
			return infra.image_err_resp(.bad_request, msg, 'readonly_base_skill')
		}
		return infra.image_err_resp(.internal_server_error, 'failed to delete skill', 'skill_delete_failed')
	}
	return infra.image_json_resp(.ok, '{"ok":true,"deleted":true,"id":${wire.jstr(clean)}}')
}

fn exec_agent_skill_tool(mut irh ImageAgentRouteState, mut s ImageAgentSession, tool_name string, args_map map[string]json2.Any) ImageAgentToolOutcome {
	match tool_name {
		'list_skills' {
			s.mu.@lock()
			client_raw := s.client_skills_json
			s.mu.unlock()
			all := merge_agent_skills(mut irh, parse_client_skills_json(client_raw))
			filter_tag := json_opt_str(args_map, 'tag', '').trim_space().to_lower()
			filter_src := json_opt_str(args_map, 'source', '').trim_space().to_lower()
			if filter_src.len > 0 && filter_src !in ['base', 'server', 'session'] {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_skill_source'
					result_json: '{"ok":false,"error_code":"invalid_skill_source","source":${wire.jstr(filter_src)}}'
					summary:     'Invalid skill source (expected base, server, or session)'
				}
			}
			mut rows := []string{cap: all.len}
			for sk in all {
				if filter_src.len > 0 && sk.source != filter_src {
					continue
				}
				if filter_tag.len > 0 && filter_tag !in sk.tags {
					continue
				}
				rows << image_agent_skill_summary_json(sk)
			}
			return ImageAgentToolOutcome{
				ok:          true
				result_json: '{"ok":true,"count":${rows.len},"skills":[${rows.join(',')}]}'
				summary:     'Listed ${rows.len} agent skill(s)'
			}
		}
		'read_skill' {
			id := (if v := args_map['id'] {
				if v is json2.Null { '' } else { v.str() }
			} else {
				''
			}).trim_space().to_lower()
			if !validate_agent_skill_id(id) {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_skill_id'
					result_json: '{"ok":false,"error_code":"invalid_skill_id","id":${wire.jstr(id)}}'
					summary:     'Invalid skill id'
				}
			}
			s.mu.@lock()
			client_raw := s.client_skills_json
			s.mu.unlock()
			all := merge_agent_skills(mut irh, parse_client_skills_json(client_raw))
			for sk in all {
				if sk.id == id {
					return ImageAgentToolOutcome{
						ok:          true
						result_json: '{"ok":true,"skill":${image_agent_skill_to_json(sk)}}'
						summary:     'Read skill ${sk.id} (${sk.source})'
					}
				}
			}
			mut avail := []string{cap: all.len}
			for sk in all {
				avail << wire.jstr(sk.id)
			}
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'skill_not_found'
				result_json: '{"ok":false,"error_code":"skill_not_found","id":${wire.jstr(id)},"available_ids":[${avail.join(',')}]}'
				summary:     'Skill not found: ${id}'
			}
		}
		'save_skill' {
			raw_scope := (if v := args_map['scope'] {
				if v is json2.Null { 'session' } else { v.str() }
			} else {
				'session'
			}).trim_space().to_lower()
			scope := if raw_scope.len == 0 { 'session' } else { raw_scope }
			if scope !in ['session', 'server'] {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_skill_scope'
					result_json: '{"ok":false,"error_code":"invalid_skill_scope","scope":${wire.jstr(scope)}}'
					summary:     'Invalid skill scope (expected session or server)'
				}
			}
			sk := parse_agent_skill_map(args_map, scope) or {
				detail := infra.sanitize_agent_error_detail(err.msg(), 'invalid skill')
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_skill'
					result_json: '{"ok":false,"error_code":"invalid_skill","reason":${wire.jstr(detail)}}'
					summary:     'Invalid skill: ${detail}'
				}
			}
			if is_base_agent_skill_id(sk.id) {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'readonly_base_skill'
					result_json: '{"ok":false,"error_code":"readonly_base_skill","id":${wire.jstr(sk.id)}}'
					summary:     'Cannot overwrite read-only base skill ${sk.id}'
				}
			}
			if scope == 'server' {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'forbidden_skill_scope'
					result_json: '{"ok":false,"error_code":"forbidden_skill_scope","scope":"server","reason":"server-scoped skill writes require the admin HTTP API"}'
					summary:     'Server skill writes require admin HTTP API; use scope="session"'
				}
			}
			s.mu.@lock()
			mut cur := parse_client_skills_json(s.client_skills_json)
			mut replaced := false
			for i, item in cur {
				if item.id == sk.id {
					cur[i] = sk
					replaced = true
					break
				}
			}
			if !replaced {
				if cur.len >= image_agent_max_custom_skills {
					s.mu.unlock()
					return ImageAgentToolOutcome{
						ok:          false
						error_code:  'skills_limit_reached'
						result_json: '{"ok":false,"error_code":"skills_limit_reached","max":${image_agent_max_custom_skills}}'
						summary:     'Session skills limit reached'
					}
				}
				cur << sk
			}
			s.client_skills_json = image_agent_skills_list_to_json(cur)
			s.mu.unlock()
			sk_json := image_agent_skill_to_json(sk)
			ui_payload := '{"action":"save_skill","params":${sk_json}}'
			return ImageAgentToolOutcome{
				ok:             true
				ui_action_json: ui_payload
				result_json:    '{"ok":true,"scope":"session","skill":${sk_json},"emitted":true}'
				summary:        'Saved session skill ${sk.id}'
			}
		}
		'delete_skill' {
			id := (if v := args_map['id'] {
				if v is json2.Null { '' } else { v.str() }
			} else {
				''
			}).trim_space().to_lower()
			if !validate_agent_skill_id(id) {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_skill_id'
					result_json: '{"ok":false,"error_code":"invalid_skill_id","id":${wire.jstr(id)}}'
					summary:     'Invalid skill id'
				}
			}
			if is_base_agent_skill_id(id) {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'readonly_base_skill'
					result_json: '{"ok":false,"error_code":"readonly_base_skill","id":${wire.jstr(id)}}'
					summary:     'Cannot delete read-only base skill ${id}'
				}
			}
			raw_scope := (if v := args_map['scope'] {
				if v is json2.Null { 'session' } else { v.str() }
			} else {
				'session'
			}).trim_space().to_lower()
			scope := if raw_scope.len == 0 { 'session' } else { raw_scope }
			if scope !in ['session', 'server'] {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_skill_scope'
					result_json: '{"ok":false,"error_code":"invalid_skill_scope","scope":${wire.jstr(scope)}}'
					summary:     'Invalid skill scope (expected session or server)'
				}
			}
			if scope == 'server' {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'forbidden_skill_scope'
					result_json: '{"ok":false,"error_code":"forbidden_skill_scope","scope":"server","reason":"server-scoped skill deletes require the admin HTTP API"}'
					summary:     'Server skill deletes require admin HTTP API; use scope="session"'
				}
			}
			s.mu.@lock()
			cur := parse_client_skills_json(s.client_skills_json)
			mut next := []ImageAgentSkill{cap: cur.len}
			mut removed := false
			for item in cur {
				if item.id == id {
					removed = true
					continue
				}
				next << item
			}
			if removed {
				s.client_skills_json = image_agent_skills_list_to_json(next)
			}
			s.mu.unlock()
			if !removed {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'skill_not_found'
					result_json: '{"ok":false,"error_code":"skill_not_found","scope":"session","id":${wire.jstr(id)}}'
					summary:     'Session skill not found: ${id}'
				}
			}
			ui_payload := '{"action":"delete_skill","params":{"id":${wire.jstr(id)}}}'
			return ImageAgentToolOutcome{
				ok:             true
				ui_action_json: ui_payload
				result_json:    '{"ok":true,"scope":"session","deleted":true,"id":${wire.jstr(id)},"emitted":true}'
				summary:        'Deleted session skill ${id}'
			}
		}
		else {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'unknown_tool'
				result_json: '{"ok":false,"error_code":"unknown_tool","tool":${wire.jstr(tool_name)}}'
				summary:     'Unknown skill tool'
			}
		}
	}
}
