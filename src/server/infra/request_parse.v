// Pure request parsing helpers shared across server protocols and server.http
// without scheduler, cognition, model, or server.http dependencies.
module infra

import contracts
import json2
import math
import server.security
import server.wire
import strings
import tokenizer

pub fn parse_tools(req_map map[string]json2.Any) []tokenizer.ChatTool {
	mut out := []tokenizer.ChatTool{}
	tools_any := req_map['tools'] or { return out }
	for item in tools_any.as_array() {
		tm := item.as_map()
		ttype := (tm['type'] or { json2.Any('function') }).str()
		fn_map := (tm['function'] or { json2.Any(map[string]json2.Any{}) }).as_map()
		raw_name := (fn_map['name'] or { json2.Any('') }).str()
		name := security.sanitize_control_text_boundary(raw_name).sanitized.trim_space()
		if name.len == 0 {
			continue
		}
		desc := (fn_map['description'] or { json2.Any('') }).str()
		params_str := if p := fn_map['parameters'] { p.json_str() } else { '{}' }
		out << tokenizer.ChatTool{
			tool_type: ttype
			function:  tokenizer.ChatToolFunction{
				name:        name
				description: desc
				parameters:  params_str
			}
		}
	}
	return out
}

fn parse_image_detail_opt(m map[string]json2.Any, fallback string) string {
	if dv := m['detail'] {
		d := dv.str().trim_space().to_lower()
		if d in ['low', 'high', 'auto'] {
			return d
		}
	}
	return fallback
}

pub fn parse_video_fps_opt(m map[string]json2.Any, default_fps f32) f32 {
	for k in ['fps', 'video_fps'] {
		if fv := m[k] {
			v := f32(fv.f64())
			if v > 0.0 && v <= 60.0 {
				return v
			}
		}
	}
	return default_fps
}

fn extract_frame_url_list(arr []json2.Any) []string {
	mut frames := []string{cap: arr.len}
	for item in arr {
		match item {
			string {
				s := item.trim_space()
				if s.len > 0 {
					frames << s
				}
			}
			map[string]json2.Any {
				u := (item['url'] or { item['image_url'] or { json2.Any('') } }).str().trim_space()
				if u.len > 0 {
					frames << u
				}
			}
			else {}
		}
	}
	return frames
}

pub fn extract_media_attachment(pm map[string]json2.Any) ?MediaAttachment {
	return extract_media_attachment_with_fps(pm, f32(2.0))
}

pub fn extract_media_attachment_with_fps(pm map[string]json2.Any, default_fps f32) ?MediaAttachment {
	ptype := (pm['type'] or { json2.Any('') }).str().trim_space().to_lower()
	top_detail := parse_image_detail_opt(pm, '')
	match ptype {
		'image_url', 'input_image' {
			if iu := pm['image_url'] {
				match iu {
					string {
						return MediaAttachment{ kind: 'image', url: iu.trim_space(), detail: top_detail }
					}
					map[string]json2.Any {
						return MediaAttachment{
							kind:   'image'
							url:    (iu['url'] or { json2.Any('') }).str().trim_space()
							detail: parse_image_detail_opt(iu, top_detail)
						}
					}
					else {}
				}
			}
			if u := pm['url'] {
				return MediaAttachment{ kind: 'image', url: u.str().trim_space(), detail: top_detail }
			}
		}
		'image' {
			if src_any := pm['source'] {
				sm := src_any.as_map()
				stype := (sm['type'] or { json2.Any('') }).str().trim_space().to_lower()
				if stype == 'base64' {
					mt := (sm['media_type'] or { json2.Any('image/png') }).str().trim_space()
					data := (sm['data'] or { json2.Any('') }).str().trim_space()
					return MediaAttachment{
						kind:   'image'
						url:    if data.len > 0 {
							'data:${mt};base64,${data}'
						} else {
							'data:${mt};base64,'
						}
						detail: top_detail
					}
				}
				if stype == 'url' {
					return MediaAttachment{ kind: 'image', url: (sm['url'] or { json2.Any('') }).str().trim_space(), detail: top_detail }
				}
			}
			if iu := pm['image_url'] {
				match iu {
					string {
						return MediaAttachment{ kind: 'image', url: iu.trim_space(), detail: top_detail }
					}
					map[string]json2.Any {
						return MediaAttachment{
							kind:   'image'
							url:    (iu['url'] or { json2.Any('') }).str().trim_space()
							detail: parse_image_detail_opt(iu, top_detail)
						}
					}
					else {}
				}
			}
			if u := pm['url'] {
				return MediaAttachment{ kind: 'image', url: u.str().trim_space(), detail: top_detail }
			}
		}
		'video_url', 'input_video', 'video' {
			top_fps := parse_video_fps_opt(pm, default_fps)
			if v_any := pm['video'] {
				match v_any {
					[]json2.Any {
						frames := extract_frame_url_list(v_any)
						if frames.len > 0 {
							return MediaAttachment{
								kind:       'video'
								url:        frames[0]
								frame_urls: frames
								fps:        top_fps
							}
						}
					}
					string {
						return MediaAttachment{
							kind: 'video'
							url:  v_any.trim_space()
							fps:  top_fps
						}
					}
					else {}
				}
			}
			if f_any := pm['frames'] {
				match f_any {
					[]json2.Any {
						frames := extract_frame_url_list(f_any)
						if frames.len > 0 {
							return MediaAttachment{
								kind:       'video'
								url:        frames[0]
								frame_urls: frames
								fps:        top_fps
							}
						}
					}
					else {}
				}
			}
			if vu := pm['video_url'] {
				match vu {
					string {
						return MediaAttachment{
							kind: 'video'
							url:  vu.trim_space()
							fps:  top_fps
						}
					}
					[]json2.Any {
						frames := extract_frame_url_list(vu)
						if frames.len > 0 {
							return MediaAttachment{
								kind:       'video'
								url:        frames[0]
								frame_urls: frames
								fps:        top_fps
							}
						}
					}
					map[string]json2.Any {
						fps := parse_video_fps_opt(vu, top_fps)
						if vf := vu['frames'] {
							if vf is []json2.Any {
								frames := extract_frame_url_list(vf)
								if frames.len > 0 {
									return MediaAttachment{
										kind:       'video'
										url:        frames[0]
										frame_urls: frames
										fps:        fps
									}
								}
							}
						}
						return MediaAttachment{
							kind: 'video'
							url:  (vu['url'] or { json2.Any('') }).str().trim_space()
							fps:  fps
						}
					}
					else {}
				}
			}
			if u := pm['url'] {
				return MediaAttachment{
					kind: 'video'
					url:  u.str().trim_space()
					fps:  top_fps
				}
			}
		}
		else {}
	}
	return none
}

pub fn is_audio_content_part_type(ptype string) bool {
	p := ptype.trim_space().to_lower()
	return p == 'audio_url' || p == 'input_audio' || p == 'audio'
}

pub fn is_media_content_part_type(ptype string) bool {
	p := ptype.trim_space().to_lower()
	return p == 'image_url' || p == 'input_image' || p == 'image' || p == 'video_url'
		|| p == 'input_video' || p == 'video' || p == 'audio_url' || p == 'input_audio'
		|| p == 'audio'
}

pub fn json_any_non_null_str(val json2.Any) string {
	return match val {
		json2.Null { '' }
		string { val }
		else { val.str() }
	}
}

pub fn parse_messages_with_media_validated(req_map map[string]json2.Any) !([]tokenizer.ChatMessage, []MediaAttachment) {
	req_video_fps := parse_video_fps_opt(req_map, f32(2.0))
	msgs_any := (req_map['messages'] or { json2.Any([]json2.Any{}) }).as_array()
	mut msgs := []tokenizer.ChatMessage{cap: msgs_any.len}
	mut media := []MediaAttachment{}
	for item in msgs_any {
		mm := item.as_map()
		role := (mm['role'] or { json2.Any('user') }).str()
		mut tcalls := []tokenizer.ChatToolCall{}
		if tcs := mm['tool_calls'] {
			for tc_any in tcs.as_array() {
				tcm := tc_any.as_map()
				fnm := (tcm['function'] or { json2.Any(map[string]json2.Any{}) }).as_map()
				args_val := fnm['arguments'] or { json2.Any('') }
				args_str := match args_val {
					string { args_val }
					else { args_val.json_str() }
				}
				tcalls << tokenizer.ChatToolCall{
					id:        wire.sanitize_utf8((tcm['id'] or { json2.Any('') }).str())
					call_type: (tcm['type'] or { json2.Any('function') }).str()
					name:      wire.sanitize_utf8((fnm['name'] or { json2.Any('') }).str())
					arguments: wire.sanitize_utf8(args_str)
				}
			}
		}
		mut content_str := ''
		if c_any := mm['content'] {
			match c_any {
				json2.Null {
					content_str = ''
				}
				string {
					content_str = wire.sanitize_utf8(c_any)
				}
				[]json2.Any {
					mut csb := strings.new_builder(128)
					for part in c_any {
						match part {
							string {
								csb.write_string(wire.sanitize_utf8(part))
							}
							else {
								pm := part.as_map()
								ptype := (pm['type'] or { json2.Any('text') }).str()
								if ptype == 'text' || ptype == 'input_text' {
									csb.write_string(wire.sanitize_utf8((pm['text'] or { json2.Any('') }).str()))
								} else if is_audio_content_part_type(ptype) {
									contracts.validate_media_role(role)!
									return error('unsupported_feature: audio input (${ptype}) is not supported')
								} else if att := extract_media_attachment_with_fps(pm, req_video_fps) {
									contracts.validate_media_role(role)!
									midx := media.len
									media << att
									csb.write_string('<|esv_media_${midx}|>')
								} else if is_media_content_part_type(ptype) {
									contracts.validate_media_role(role)!
								}
							}
						}
					}
					content_str = csb.str()
				}
				else {
					content_str = wire.sanitize_utf8(c_any.str())
				}
			}
		}
		mut reasoning_str := ''
		if rc_any := mm['reasoning_content'] {
			reasoning_str = wire.sanitize_utf8(json_any_non_null_str(rc_any))
		}
		if reasoning_str.len == 0 {
			if r_any := mm['reasoning'] {
				reasoning_str = wire.sanitize_utf8(json_any_non_null_str(r_any))
			}
		}
		tool_call_id_str := if tcid_any := mm['tool_call_id'] {
			wire.sanitize_utf8(json_any_non_null_str(tcid_any))
		} else {
			''
		}
		name_str := if name_any := mm['name'] {
			wire.sanitize_utf8(json_any_non_null_str(name_any))
		} else {
			''
		}
		msgs << tokenizer.ChatMessage{
			role:              role
			content:           content_str
			reasoning_content: reasoning_str
			tool_calls:        tcalls
			tool_call_id:      tool_call_id_str
			name:              name_str
		}
	}
	return msgs, media
}

pub fn parse_messages_with_media(req_map map[string]json2.Any) ([]tokenizer.ChatMessage, []MediaAttachment) {
	return parse_messages_with_media_validated(req_map) or {
		eprintln('[engine-synthesis] warning: parse_messages_with_media failed: ${err}')
		return []tokenizer.ChatMessage{}, []MediaAttachment{}
	}
}

pub fn parse_messages(req_map map[string]json2.Any) []tokenizer.ChatMessage {
	msgs, _ := parse_messages_with_media(req_map)
	return msgs
}

// validate_max_tokens_fields enforces strict positive integer parsing (>= 1)
// on every present, non-null max_tokens/max_completion_tokens/max_new_tokens key.
// Explicit null is preserved as absent/default (returns -1).
pub fn validate_max_tokens_fields(req_map map[string]json2.Any) !int {
	mut found := false
	mut chosen := -1
	for mk in ['max_tokens', 'max_completion_tokens', 'max_new_tokens'] {
		v := req_map[mk] or { continue }
		if v is json2.Null {
			continue
		}
		n := parse_strict_int_any(v) or {
			return error('${mk} must be a positive integer')
		}
		if n < 1 {
			return error('${mk} must be >= 1')
		}
		if !found {
			chosen = n
			found = true
		}
	}
	return chosen
}

pub fn parse_sampler_params(req_map map[string]json2.Any) contracts.SamplerParams {
	mut p := contracts.SamplerParams{}
	mut has_temp := false
	mut has_top_p := false
	mut has_top_k := false
	mut has_min_p := false
	if v := req_map['temperature'] {
		if f := parse_finite_f32_any(v) {
			p.temperature = f
			has_temp = true
		}
	}
	if v := req_map['top_p'] {
		if f := parse_finite_f32_any(v) {
			p.top_p = f
			has_top_p = true
		}
	}
	if 'top_p' !in req_map {
		if v := req_map['typical_p'] {
			if f := parse_finite_f32_any(v) {
				p.top_p = f
				has_top_p = true
			}
		}
	}
	if v := req_map['top_k'] {
		if n := parse_strict_int_any(v) {
			p.top_k = n
			has_top_k = true
		}
	}
	if v := req_map['min_p'] {
		if f := parse_finite_f32_any(v) {
			p.min_p = f
			has_min_p = true
		}
	}
	if v := req_map['repetition_penalty'] {
		if f := parse_finite_f32_any(v) {
			p.repetition_penalty = f
		}
	}
	if v := req_map['presence_penalty'] {
		if f := parse_finite_f32_any(v) {
			p.presence_penalty = f
		}
	}
	if v := req_map['frequency_penalty'] {
		if f := parse_finite_f32_any(v) {
			p.frequency_penalty = f
		}
	}
	if v := req_map['seed'] {
		if s := parse_strict_i64_any(v) {
			p.seed = s
		}
	}
	mut has_max_toks := false
	for mk in ['max_tokens', 'max_completion_tokens', 'max_new_tokens'] {
		if !has_max_toks {
			if v := req_map[mk] {
				if v is json2.Null {
					continue
				}
				if n := parse_strict_int_any(v) {
					if n >= 1 {
						p.max_tokens = n
						has_max_toks = true
					}
				}
			}
		}
	}
	if s := req_map['stop'] {
		match s {
			string {
				if s.len > 0 {
					p.stop = [s]
				}
			}
			[]json2.Any {
				for item in s {
					st := item.str()
					if st.len > 0 {
						p.stop << st
					}
				}
			}
			else {}
		}
	}
	if bs := req_map['banned_strings'] {
		match bs {
			string {
				if bs.len > 0 && bs !in p.stop {
					p.stop << bs
				}
			}
			[]json2.Any {
				for item in bs {
					st := item.str()
					if st.len > 0 && st !in p.stop {
						p.stop << st
					}
				}
			}
			else {}
		}
	}
	model_hint := if mv := req_map['model'] {
		if mv is json2.Null { '' } else { mv.str() }
	} else {
		''
	}
	return contracts.resolve_effective_sampling(p, has_temp, has_top_p, has_top_k, has_min_p,
		model_hint, false, contracts.SamplerParams{})
}

fn extract_tools_json(req_map map[string]json2.Any) string {
	if ta := req_map['tools'] {
		match ta {
			[]json2.Any {
				if ta.len > 0 {
					return ta.json_str()
				}
			}
			else {}
		}
	}
	return ''
}

// extract_template_json_validated extracts tools and response_format JSON while
// failing closed on empty/malformed guided_json and delegating structured_outputs
// validation to wire.parse_structured_outputs_spec (rejecting empty json and json_object:false).
pub fn extract_template_json_validated(req_map map[string]json2.Any) !(string, string) {
	tools_json := extract_tools_json(req_map)
	mut response_format_json := ''
	if rf := req_map['response_format'] {
		match rf {
			map[string]json2.Any {
				rf_type := (rf['type'] or { json2.Any('text') }).str()
				if rf_type == 'json_schema' || rf_type == 'json_object' || 'json_schema' in rf
					|| 'properties' in rf {
					response_format_json = rf.json_str()
				}
			}
			else {}
		}
	}
	if rts := req_map['response_templates'] {
		rt_str := rts.json_str()
		if rt_str.len > 2 {
			if response_format_json.len == 0 {
				response_format_json = '{"response_templates":${rt_str}}'
			} else {
				response_format_json = '{"response_format":${response_format_json},"response_templates":${rt_str}}'
			}
		}
	}
	if gj := req_map['guided_json'] {
		match gj {
			json2.Null {}
			string {
				s := gj.trim_space()
				if s.len == 0 {
					return error('guided_json must not be empty')
				}
				_, _ := wire.parse_structured_outputs_spec(json2.Any({
					'json': json2.Any(s)
				})) or { return error(err.msg().replace('structured_outputs.json', 'guided_json')) }
				if response_format_json.len == 0 {
					response_format_json = '{"type":"json_schema","json_schema":{"name":"guided","schema":${s}}}'
				}
			}
			map[string]json2.Any {
				if gj.len == 0 {
					return error('guided_json must not be empty')
				}
				if response_format_json.len == 0 {
					response_format_json = '{"type":"json_schema","json_schema":{"name":"guided","schema":${gj.json_str()}}}'
				}
			}
			else {
				return error('guided_json must be an object or JSON string')
			}
		}
	}
	if so := req_map['structured_outputs'] {
		_, _ := wire.parse_structured_outputs_spec(so)!
		if response_format_json.len == 0 {
			if so is map[string]json2.Any {
				if sj := so['json'] {
					sj_str := match sj {
						string { sj.trim_space() }
						else { sj.json_str() }
					}
					if sj_str.len > 0 {
						response_format_json = '{"type":"json_schema","json_schema":{"name":"structured","schema":${sj_str}}}'
					}
				}
			}
		}
	}
	return tools_json, response_format_json
}

pub fn validate_logit_bias_field(req_map map[string]json2.Any) ! {
	lb := req_map['logit_bias'] or { return }
	if lb is json2.Null || lb is map[string]json2.Any {
		return
	}
	return error('logit_bias must be an object')
}

// parse_logit_bias_value validates a single logit_bias entry as finite and clamps
// it to [-100, 100], matching resolve_text_logit_bias.
pub fn parse_logit_bias_value(v json2.Any) ?f32 {
	bv := parse_finite_f32_any(v) or { return none }
	if bv > f32(100.0) {
		return f32(100.0)
	}
	if bv < f32(-100.0) {
		return f32(-100.0)
	}
	return bv
}

pub fn parse_logit_bias(req_map map[string]json2.Any) map[int]f32 {
	mut out := map[int]f32{}
	if lb := req_map['logit_bias'] {
		if lb is map[string]json2.Any {
			for k, v in lb {
				ks := k.trim_space()
				if ks.len == 0 {
					continue
				}
				mut all_digits := true
				for ch in ks.bytes() {
					if ch < `0` || ch > `9` {
						all_digits = false
						break
					}
				}
				if all_digits {
					tid := parse_strict_int_any(json2.Any(ks)) or { continue }
					if bv := parse_logit_bias_value(v) {
						out[tid] = bv
					}
				}
			}
		}
	}
	if bt := req_map['banned_tokens'] {
		if bt is []json2.Any {
			for item in bt {
				tid := item.int()
				if tid >= 0 {
					out[tid] = f32(-1e9)
				}
			}
		}
	}
	return out
}

pub fn parse_logprobs_opts(req_map map[string]json2.Any) !(bool, int) {
	mut want := false
	mut top_n := 0
	if lp := req_map['logprobs'] {
		match lp {
			json2.Null {}
			bool {
				want = lp
			}
			int, i64, f64, f32 {
				n := parse_strict_int_any(lp) or {
					return error('logprobs must be a boolean or non-negative integer')
				}
				if n < 0 {
					return error('logprobs must be >= 0')
				}
				if n > 0 {
					want = true
					top_n = n
				}
			}
			else {
				return error('logprobs must be a boolean or non-negative integer')
			}
		}
	}
	if tlp := req_map['top_logprobs'] {
		match tlp {
			json2.Null {}
			int, i64, f64, f32 {
				n := parse_strict_int_any(tlp) or { return error('top_logprobs must be an integer') }
				if n < 0 {
					return error('top_logprobs must be >= 0')
				}
				if n > 0 {
					want = true
					top_n = n
				}
			}
			else {
				return error('top_logprobs must be an integer')
			}
		}
	}
	if top_n > 20 {
		top_n = 20
	}
	return want, top_n
}

pub fn parse_loopcd_overrides(req_map map[string]json2.Any) !(bool, f32, bool, int) {
	mut has_omega := false
	mut omega := f32(0.0)
	if v := req_map['loopcd_omega'] {
		if !(v is json2.Null) {
			f := match v {
				int { f64(v) }
				i64 { f64(v) }
				f64 { v }
				else { return error('loopcd_omega must be a number in 0.0..2.0') }
			}
			if math.is_nan(f) || math.is_inf(f, 0) || f < 0.0 || f > 2.0 {
				return error('loopcd_omega must be in 0.0..2.0, got ${f}')
			}
			has_omega = true
			omega = f32(f)
		}
	}
	mut has_ref := false
	mut ref_idx := 0
	if v := req_map['loopcd_ref'] {
		if !(v is json2.Null) {
			rf := match v {
				int { f64(v) }
				i64 { f64(v) }
				f64 { v }
				else { return error('loopcd_ref must be an integer in 0..4') }
			}
			if math.is_nan(rf) || math.is_inf(rf, 0) || math.floor(rf) != rf || rf < 0.0 || rf > 4.0 {
				return error('loopcd_ref must be an integer in 0..4, got ${rf}')
			}
			has_ref = true
			ref_idx = int(rf)
		}
	}
	return has_omega, omega, has_ref, ref_idx
}

pub fn parse_decode_mode_opt(req_map map[string]json2.Any) !string {
	dm := req_map['decode_mode'] or { return 'default' }
	if dm is json2.Null {
		return 'default'
	}
	if dm !is string {
		return error('decode_mode must be a string (default, spec, or nospec)')
	}
	mode := dm.str().trim_space().to_lower()
	if mode.len == 0 || mode in ['default', 'spec', 'nospec'] {
		return if mode.len == 0 { 'default' } else { mode }
	}
	return error('invalid decode_mode "${mode}": expected default, spec, or nospec')
}

// parse_prompt_logprobs_opt_validated enforces strict JSON integer validation
// (matching parse_logprobs_opts top_logprobs semantics): absent/null -> 0,
// non-negative integer clamped to <= 20, rejecting bool, string, array, object,
// fractional/non-finite float, and negative values.
pub fn parse_prompt_logprobs_opt_validated(req_map map[string]json2.Any) !int {
	plp := req_map['prompt_logprobs'] or { return 0 }
	match plp {
		json2.Null {
			return 0
		}
		int, i64, f64, f32 {
			n := parse_strict_int_any(plp) or {
				return error('prompt_logprobs must be a non-negative integer')
			}
			if n < 0 {
				return error('prompt_logprobs must be >= 0')
			}
			if n > 20 {
				return 20
			}
			return n
		}
		else {
			return error('prompt_logprobs must be a non-negative integer')
		}
	}
}

// parse_prompt_logprobs_opt is a compatibility wrapper for unmigrated callers
// (e.g. server/http); invalid values log one of the two constant parser error
// literals (no raw user payload, per Rule 43) and fall back to 0.
pub fn parse_prompt_logprobs_opt(req_map map[string]json2.Any) int {
	return parse_prompt_logprobs_opt_validated(req_map) or {
		eprintln('[server] warn=invalid_prompt_logprobs err=${err.msg()}')
		return 0
	}
}

pub fn parse_reasoning_effort_opt(req_map map[string]json2.Any) string {
	mut effort := ''
	if re_any := req_map['reasoning_effort'] {
		if !(re_any is json2.Null) {
			effort = re_any.str().trim_space().to_lower()
		}
	}
	if effort.len == 0 {
		if r_any := req_map['reasoning'] {
			if !(r_any is json2.Null) {
				rm := r_any.as_map()
				if ef_any := rm['effort'] {
					if !(ef_any is json2.Null) {
						effort = ef_any.str().trim_space().to_lower()
					}
				}
			}
		}
	}
	return effort
}
