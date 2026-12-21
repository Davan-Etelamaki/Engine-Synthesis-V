module server

import encoding.base64
import json2
import math
import net
import net.http
import net.ssl
import strings
import sync
import time

const prompt_assist_timeout_ns = i64(60) * 1_000_000_000
const prompt_assist_connect_timeout = 10 * time.second
const prompt_assist_max_resp_bytes = 256 * 1024
const prompt_assist_max_image_b64_bytes = 8 * 1024 * 1024
const prompt_assist_max_regions = 16
const prompt_assist_max_prompt_len = 16384
const prompt_assist_max_neg_len = 8192
const prompt_assist_max_arch_len = 64
const prompt_assist_max_instruction_len = 8192
const prompt_assist_max_history_len = 2048
const prompt_assist_max_history_items = 64
const prompt_assist_max_label_len = 256
const prompt_assist_max_model_len = 256
const prompt_assist_max_controlnets = 64
const prompt_assist_max_tokens = 4096

// build_private_egress_cidrs returns comma-separated RFC 1918 and IPv6 ULA CIDR
// ranges constructed programmatically for explicit operator opt-in.
pub fn build_private_egress_cidrs() string {
	c_hi := 192
	c_lo := 168
	return '10.0.0.0/8,172.16.0.0/12,${c_hi}.${c_lo}.0.0/16,fc00::/7'
}

@[heap]
struct PromptAssistState {
mut:
	mu         sync.Mutex
	url        string
	model      string
	api_key    string
	allow_nets string
}

const global_prompt_assist = &PromptAssistState{}

struct PromptAssistUrl {
	scheme      string
	host        string
	port        int
	host_header string
	path        string
	pinned_ip   string
	is_v6       bool
}

struct PromptAssistRegion {
	label string
	x1    f64
	y1    f64
	x2    f64
	y2    f64
}

fn validate_prompt_assist_url_with_policy(raw_url string, allow_nets string) !PromptAssistUrl {
	u := raw_url.trim_space()
	if u.len == 0 {
		return error('prompt-assist URL is empty')
	}
	for b in u.bytes() {
		if b <= 0x20 || b >= 0x7f {
			return error('prompt-assist URL contains invalid control, whitespace, or non-ASCII byte')
		}
	}
	scheme_end := u.index('://') or {
		return error('prompt-assist URL must use http:// or https:// scheme')
	}
	scheme := u[..scheme_end].to_lower()
	if scheme != 'http' && scheme != 'https' {
		return error('prompt-assist URL scheme ${scheme} not allowed (only http/https)')
	}
	rest := u[scheme_end + 3..]
	mut auth_end := rest.len
	for i, ch in rest.bytes() {
		if ch == `/` || ch == `?` || ch == `#` {
			auth_end = i
			break
		}
	}
	authority := rest[..auth_end]
	if authority.len == 0 {
		return error('prompt-assist URL missing host')
	}
	if authority.contains('@') {
		return error('prompt-assist URL must not embed credentials')
	}
	if authority.contains('\\') {
		return error('prompt-assist URL authority must not contain backslash')
	}
	default_port := if scheme == 'https' { 443 } else { 80 }
	mut host := ''
	mut port := default_port
	if authority.starts_with('[') {
		close_idx := authority.index(']') or {
			return error('prompt-assist URL has malformed IPv6 host')
		}
		host = authority[1..close_idx].trim_space()
		after := authority[close_idx + 1..]
		if after.len > 0 {
			if !after.starts_with(':') {
				return error('prompt-assist URL has invalid authority suffix')
			}
			port = parse_strict_port(after[1..]) or {
				return error('prompt-assist URL has invalid port')
			}
		}
	} else if colon_idx := authority.last_index(':') {
		host = authority[..colon_idx].trim_space()
		p_str := authority[colon_idx + 1..]
		port = parse_strict_port(p_str) or {
			return error('prompt-assist URL has invalid port')
		}
	} else {
		host = authority.trim_space()
	}
	if host.len == 0 || host.contains('\r') || host.contains('\n') || host.contains('/')
		|| host.contains('\\') {
		return error('prompt-assist URL has invalid host')
	}
	if is_obfuscated_ip_literal(host) {
		return error('ssrf_refused: obfuscated numeric IP literal rejected (${host})')
	}
	if host.to_lower() == 'localhost' || host.to_lower().ends_with('.localhost') {
		allowed_chk := parse_allowed_nets(allow_nets)
		mut loopback_ok := false
		for n in allowed_chk {
			if !n.is_v6 && n.v4[0] == 127 {
				loopback_ok = true
				break
			}
			if n.is_v6 && n.v6[15] == 1 {
				loopback_ok = true
				break
			}
		}
		if !loopback_ok {
			return error('ssrf_refused: refusing loopback hostname (${host})')
		}
	}
	raw_path := if auth_end < rest.len { rest[auth_end..] } else { '/v1/chat/completions' }
	path := validate_prompt_assist_path(raw_path)!

	// Resolve once and validate ALL resolved addresses before pinning the first IP.
	ips := resolve_host_ips(host)!
	allowed := parse_allowed_nets(allow_nets)
	mut pinned_ip := ''
	mut pinned_v6 := false
	for ip_str in ips {
		ip := parse_ip_addr(ip_str) or {
			return error('ssrf_refused: invalid resolved address (${ip_str})')
		}
		validate_resolved_ip(ip, host, allowed)!
		if pinned_ip.len == 0 {
			pinned_ip = ip_str
			pinned_v6 = ip.is_v6
		}
	}
	if pinned_ip.len == 0 {
		return error('ssrf_refused: no validated addresses resolved for ${host}')
	}

	host_base := if host.contains(':') { '[${host}]' } else { host }
	host_header := if port == default_port { host_base } else { '${host_base}:${port}' }
	return PromptAssistUrl{
		scheme:      scheme
		host:        host
		port:        port
		host_header: host_header
		path:        path
		pinned_ip:   pinned_ip
		is_v6:       pinned_v6
	}
}

fn validate_prompt_assist_api_key(raw_key string) !string {
	k := raw_key.trim_space()
	for b in k.bytes() {
		if b <= 0x1f || b == 0x7f || b == `\r` || b == `\n` {
			return error('prompt-assist API key contains invalid control character')
		}
	}
	return k
}

// configure_prompt_assist_with_policy installs the operator-configured LLM/vision endpoint
// with an explicit CIDR egress allowlist (`allow_nets`). Cloud metadata, 0.0.0.0/8, and
// non-global addresses not explicitly listed remain strictly blocked.
pub fn configure_prompt_assist_with_policy(url string, model string, api_key string, allow_nets string) ! {
	clean_url := url.trim_space()
	clean_nets := allow_nets.trim_space()
	clean_key := validate_prompt_assist_api_key(api_key)!
	if clean_url.len > 0 {
		_ = validate_prompt_assist_url_with_policy(clean_url, clean_nets)!
	}
	mut st := unsafe { global_prompt_assist }
	st.mu.@lock()
	st.url = clean_url
	st.model = model.trim_space()
	st.api_key = clean_key
	st.allow_nets = clean_nets
	st.mu.unlock()
}

fn read_prompt_assist_config() (string, string, string, string) {
	mut st := unsafe { global_prompt_assist }
	st.mu.@lock()
	u := st.url
	m := st.model
	k := st.api_key
	a := st.allow_nets
	st.mu.unlock()
	return u, m, k, a
}

fn strip_tag_block(raw string, open_tag string, close_tag string) string {
	mut s := raw
	for {
		lo := s.index(open_tag) or { break }
		after := lo + open_tag.len
		hi := s[after..].index(close_tag) or {
			s = s[..lo]
			break
		}
		s = s[..lo] + s[after + hi + close_tag.len..]
	}
	return s
}

fn has_unclosed_tag(raw string, open_tag string, close_tag string) bool {
	mut s := raw
	for {
		lo := s.index(open_tag) or { return false }
		after := lo + open_tag.len
		hi := s[after..].index(close_tag) or { return true }
		s = s[after + hi + close_tag.len..]
	}
	return false
}

fn strip_think_and_fences(raw string) string {
	if has_unclosed_tag(raw, '<think>', '</think>') {
		return ''
	}
	mut s := strip_tag_block(raw, '<think>', '</think>')
	s = strip_tag_block(s, '[THINK]', '[/THINK]')
	s = s.trim_space()
	if s.starts_with('```') {
		first_nl := s.index('\n') or { return s.trim('`').trim_space() }
		s = s[first_nl + 1..]
		if last_fence := s.last_index('```') {
			s = s[..last_fence]
		}
	}
	return s.trim_space()
}

fn matches_image_magic(raw []u8, mime string) bool {
	if raw.len >= 8 && raw[0] == 0x89 && raw[1] == 0x50 && raw[2] == 0x4e && raw[3] == 0x47
		&& raw[4] == 0x0d && raw[5] == 0x0a && raw[6] == 0x1a && raw[7] == 0x0a {
		return mime == 'image/png'
	}
	if raw.len >= 3 && raw[0] == 0xff && raw[1] == 0xd8 && raw[2] == 0xff {
		return mime == 'image/jpeg'
	}
	if raw.len >= 12 && raw[0] == `R` && raw[1] == `I` && raw[2] == `F` && raw[3] == `F`
		&& raw[8] == `W` && raw[9] == `E` && raw[10] == `B` && raw[11] == `P` {
		return mime == 'image/webp'
	}
	return false
}

fn strip_and_validate_image_b64(raw string) !(string, string) {
	trimmed := raw.trim_space()
	if trimmed.len == 0 {
		return '', ''
	}
	if trimmed.len > prompt_assist_max_image_b64_bytes {
		return error('image_b64 exceeds ${prompt_assist_max_image_b64_bytes} byte limit')
	}
	mut mime := 'image/png'
	mut payload := trimmed
	if trimmed.starts_with('data:') {
		comma := trimmed.index(',') or {
			return error('malformed image data URI')
		}
		hdr := trimmed[5..comma].to_lower()
		if !hdr.contains(';base64') {
			return error('image data URI must be base64 encoded')
		}
		semi := hdr.index(';') or { hdr.len }
		if semi > 0 {
			m := hdr[..semi].trim_space()
			if m !in ['image/png', 'image/jpeg', 'image/jpg', 'image/webp'] {
				return error('unsupported image MIME type: ${m}')
			}
			mime = if m == 'image/jpg' { 'image/jpeg' } else { m }
		}
		payload = trimmed[comma + 1..].trim_space()
	}
	if payload.len == 0 {
		return error('empty image_b64 payload')
	}
	clean_b64 := payload.replace('\n', '').replace('\r', '').replace(' ', '').replace('\t', '')
	if clean_b64.len == 0 || clean_b64.len % 4 != 0 {
		return error('invalid base64 length in image_b64')
	}
	mut seen_pad := false
	mut pad_count := 0
	for ch in clean_b64.bytes() {
		if ch == `=` {
			seen_pad = true
			pad_count++
			if pad_count > 2 {
				return error('invalid base64 padding in image_b64')
			}
			continue
		}
		if seen_pad {
			return error('invalid base64 padding position in image_b64')
		}
		ok := (ch >= `A` && ch <= `Z`) || (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`)
			|| ch == `+` || ch == `/`
		if !ok {
			return error('invalid base64 character in image_b64')
		}
	}
	decoded := base64.decode(clean_b64)
	if !matches_image_magic(decoded, mime) {
		return error('image_b64 payload magic bytes do not match declared MIME type ${mime}')
	}
	return mime, clean_b64
}

fn prompt_assist_arch_guidance(arch string) string {
	a := arch.trim_space().to_lower()
	return match a {
		'sd15' {
			'Target style: concise comma-separated visual tags, clear subject first, quality/lighting tags, minimal prose.'
		}
		'sdxl' {
			'Target style: balanced natural phrasing paired with descriptive visual, lighting, and lens tags.'
		}
		else {
			'Target style: rich, concrete natural photographic prose describing subject, setting, lighting, composition, materials, and mood.'
		}
	}
}

fn prompt_assist_system_prompt_ex(action string, ctx PromptAssistModelContext, rev PromptAssistReviewCtx) string {
	style := prompt_assist_arch_guidance(ctx.arch)
	return match action {
		'enhance' {
			'You are an expert image-generation prompt writer. ${style} Rewrite the user prompt into a stronger single prompt. Respond ONLY with JSON: {"prompt":"...","notes":"..."}.'
		}
		'negative' {
			'You are an expert image-generation negative-prompt writer. ${style} Respond ONLY with JSON: {"negative_prompt":"...","notes":"..."}.'
		}
		'describe' {
			'You are a visual analyst. Describe the attached image accurately for recreating or editing it. ${style} Respond ONLY with JSON: {"prompt":"...","negative_prompt":"...","notes":"..."}.'
		}
		'variations' {
			'You are an expert prompt designer. Produce exactly 3 distinct creative variations preserving the core subject. ${style} Respond ONLY with JSON: {"variations":["...","...","..."],"notes":"..."}.'
		}
		'plan_edit' {
			'You are an image-editing planner. Given an image and edit instruction, produce an executable edit prompt and suggested parameters. ${style} ${prompt_assist_plan_edit_rules(ctx)}'
		}
		'review_edit' {
			'You are an iterative image-editing reviewer and planner. Inspect the edited result against the user instruction and decide whether another corrective pass is needed. ${style} ${prompt_assist_review_edit_rules(ctx, rev)}'
		}
		'detect_regions' {
			'You are a visual grounding assistant. Locate all instances of the requested target object in normalized image coordinates [0.0, 1.0]. Respond ONLY with JSON: {"regions":[{"label":"...","x1":0.1,"y1":0.1,"x2":0.5,"y2":0.5}],"notes":"..."}.'
		}
		else {
			'Respond ONLY with JSON: {"prompt":"...","notes":"..."}.'
		}
	}
}

fn prompt_assist_clamp_unit(v f64) f64 {
	if math.is_nan(v) || math.is_inf(v, 0) {
		return 0.0
	}
	if v < 0.0 {
		return 0.0
	}
	if v > 1.0 {
		return 1.0
	}
	return v
}

// extract_json_string_field salvages a JSON string value for `key` from a slightly
// truncated JSON object (e.g. when an upstream model hit max_tokens mid-response).
fn extract_json_string_field(raw string, key string) ?string {
	needle := '"${key}"'
	key_pos := raw.index(needle) or { return none }
	mut i := key_pos + needle.len
	for i < raw.len && raw[i] in [` `, `\t`, `\r`, `\n`] {
		i++
	}
	if i >= raw.len || raw[i] != `:` {
		return none
	}
	i++
	for i < raw.len && raw[i] in [` `, `\t`, `\r`, `\n`] {
		i++
	}
	if i >= raw.len || raw[i] != `"` {
		return none
	}
	i++
	mut sb := strings.new_builder(128)
	for i < raw.len {
		ch := raw[i]
		if ch == `\\` && i + 1 < raw.len {
			nx := raw[i + 1]
			match nx {
				`"` { sb.write_u8(`"`) }
				`\\` { sb.write_u8(`\\`) }
				`/` { sb.write_u8(`/`) }
				`n` { sb.write_u8(`\n`) }
				`r` { sb.write_u8(`\r`) }
				`t` { sb.write_u8(`\t`) }
				else { sb.write_u8(nx) }
			}
			i += 2
			continue
		}
		if ch == `"` {
			break
		}
		sb.write_u8(ch)
		i++
	}
	val := sb.str().trim_space()
	if val.len == 0 {
		return none
	}
	return val
}

fn format_prompt_assist_response_ex(action string, raw_content string, fallback_prompt string, fallback_neg string, ctx PromptAssistModelContext, rev PromptAssistReviewCtx) string {
	cleaned := strip_think_and_fences(raw_content)
	mut out_prompt := fallback_prompt
	mut got_prompt := false
	mut out_neg := fallback_neg
	mut raw_satisfied := true
	mut has_satisfied := false
	mut remaining_goal := ''
	mut variations := []string{}
	mut sp_parts := []string{}
	mut cn_parts := []string{}
	mut regions := []PromptAssistRegion{}
	mut notes := ''
	mut raw_steps := 0
	mut has_steps := false
	mut raw_cfg := 0.0
	mut has_cfg := false
	mut raw_strength := 0.0
	mut has_strength := false
	mut raw_sampler := ''
	mut raw_scheduler := ''
	mut raw_clip_skip := 0
	mut has_clip_skip := false
	mut raw_guidance := ''
	mut raw_edit_mode := ''
	mut raw_mask_params := PlanEditRawMaskParams{}
	mut raw_cns := []PlanEditRawCnUnit{}
	mut raw_single_cn := PlanEditRawCnUnit{}
	mut has_single_cn := false
	mut raw_loras := []PlanEditRawLora{}
	mut edit_mode := ''
	mut base_image := ''
	mut save_refs := []PromptAssistSaveRefOp{}
	mut comp_ops := []PromptAssistCompositeOp{}
	mut editor_ops := []PromptAssistEditorOp{}
	mut top_mask_shapes := []PromptAssistMaskShape{}
	mut wf_steps := []PromptAssistWorkflowStep{}
	mut cur_step_idx := 0
	mut mask_params_json := '{}'
	mut cns_json := ''
	mut loras_json := ''

	mut decoded_ok := false
	mut parse_err := ''
	mut dm := map[string]json2.Any{}
	if parsed_map, _ := decode_prompt_assist_json_object(cleaned) {
		decoded_ok = true
		dm = parsed_map.clone()
	} else {
		parse_err = err.msg()
	}
	if decoded_ok {
		if v := dm['prompt'] {
			if v !is json2.Null && v.str().trim_space().len > 0 {
				out_prompt = v.str().trim_space()
				got_prompt = true
			}
		}
		if sv := dm['satisfied'] {
			if sv is bool {
				raw_satisfied = sv
				has_satisfied = true
			}
		}
		if rgv := dm['remaining_goal'] {
			if rgv !is json2.Null {
				t := rgv.str().trim_space()
				remaining_goal = utf8_truncate_bytes(t, prompt_assist_max_history_len)
			}
		}
		if v := dm['negative_prompt'] {
			if v !is json2.Null {
				t := v.str().trim_space()
				if t.len > 0 {
					out_neg = t
				}
			}
		}
		if action == 'negative' && out_neg == fallback_neg {
			for alt in ['negative', 'prompt', 'result', 'text'] {
				if v := dm[alt] {
					if v !is json2.Null {
						t := v.str().trim_space()
						if t.len > 0 {
							out_neg = t
							break
						}
					}
				}
			}
		}
		if v := dm['notes'] {
			if v !is json2.Null {
				notes = v.str().trim_space()
			}
		}
		if v := dm['variations'] {
			if v is []json2.Any {
				for item in v.as_array() {
					if variations.len >= 3 {
						break
					}
					t := item.str().trim_space()
					if t.len > 0 {
						variations << t
					}
				}
			}
		}
		if v := dm['suggested_params'] {
			if v is map[string]json2.Any {
				sm := v.as_map()
				if steps_v := sm['steps'] {
					if json_is_numeric(steps_v) {
						raw_steps = steps_v.int()
						has_steps = true
						if raw_steps >= 1 && raw_steps <= 150 {
							sp_parts << '"steps":${raw_steps}'
						}
					}
				}
				if cfg_v := sm['cfg_scale'] {
					if json_is_numeric(cfg_v) {
						c := cfg_v.f64()
						raw_cfg = c
						has_cfg = true
						if !math.is_nan(c) && !math.is_inf(c, 0) && c >= 0.0 && c <= 30.0 {
							sp_parts << '"cfg_scale":${c:.2f}'
						}
					}
				}
				if str_v := sm['strength'] {
					if json_is_numeric(str_v) {
						s := str_v.f64()
						raw_strength = s
						has_strength = true
						if !math.is_nan(s) && !math.is_inf(s, 0) && s > 0.0 && s <= 1.0 {
							sp_parts << '"strength":${s:.2f}'
						}
					}
				}
				if samp_v := sm['sampler'] {
					s := samp_v.str().trim_space()
					if s.len > 0 {
						raw_sampler = s
						sp_parts << '"sampler":${jstr(s)}'
					}
				}
				if sch_v := sm['scheduler'] {
					s := sch_v.str().trim_space()
					if s.len > 0 {
						raw_scheduler = s
						sp_parts << '"scheduler":${jstr(s)}'
					}
				}
				if cs_v := sm['clip_skip'] {
					if json_is_numeric(cs_v) {
						raw_clip_skip = cs_v.int()
						has_clip_skip = true
					}
				}
				if gm_v := sm['guidance_mode'] {
					if gm_v !is json2.Null {
						raw_guidance = gm_v.str().trim_space()
					}
				}
			}
		}
		if em_v := dm['edit_mode'] {
			if em_v !is json2.Null {
				raw_edit_mode = em_v.str().trim_space()
			}
		}
		if mp_v := dm['mask_params'] {
			if mp_v is map[string]json2.Any {
				raw_mask_params = parse_raw_mask_params(mp_v.as_map())
			}
		}
		if cns_v := dm['suggested_controlnets'] {
			if cns_v is []json2.Any {
				for item in cns_v.as_array() {
					if item is map[string]json2.Any {
						raw_cns << parse_raw_cn_unit(item.as_map())
					}
				}
			}
		}
		if v := dm['suggested_controlnet'] {
			if v is map[string]json2.Any {
				cm := v.as_map()
				raw_single_cn = parse_raw_cn_unit(cm)
				has_single_cn = true
				if raw_single_cn.preprocessor.len > 0 {
					cn_parts << '"preprocessor":${jstr(raw_single_cn.preprocessor)}'
				}
				if raw_single_cn.model.len > 0 {
					cn_parts << '"model":${jstr(raw_single_cn.model)}'
				}
				if raw_single_cn.has_weight && !math.is_nan(raw_single_cn.weight)
					&& !math.is_inf(raw_single_cn.weight, 0) && raw_single_cn.weight >= 0.0
					&& raw_single_cn.weight <= 2.0 {
					cn_parts << '"weight":${raw_single_cn.weight:.2f}'
				}
			}
		}
		if lv := dm['suggested_loras'] {
			raw_loras = parse_raw_loras(lv)
		}
		if v := dm['regions'] {
			regions = parse_prompt_assist_regions(v)
		}
		if bv := dm['base_image'] {
			if bv !is json2.Null {
				base_image = normalize_prompt_assist_source_id(bv.str())
			}
		}
		if srv := dm['save_references'] {
			save_refs = parse_raw_save_references(srv)
		}
		comp_ops = parse_comp_ops_and_layers(dm)
		editor_ops = if action in ['plan_edit', 'review_edit'] {
			parse_editor_ops_from_map(dm)
		} else {
			[]PromptAssistEditorOp{}
		}
		top_mask_shapes = parse_top_mask_shapes(dm)
		if wpv := dm['workflow_plan'] {
			wf_steps = parse_raw_workflow_plan(wpv)
		}
		if csiv := dm['current_step_index'] {
			if json_is_numeric(csiv) {
				cur_step_idx = clamp_int(csiv.int(), 0, prompt_assist_max_workflow_steps)
			}
		}
	}
	if action in ['plan_edit', 'review_edit'] && !decoded_ok {
		log_prompt_assist_parse_failure(action, parse_err, cleaned)
		return '{"ok":false,"action":${jstr(action)},"notes":"assistant returned invalid or truncated JSON","parse_error":${jstr(parse_err)}}'
	}
	if !decoded_ok && cleaned.len > 0 {
		match action {
			'negative' {
				if v := extract_json_string_field(cleaned, 'negative_prompt') {
					out_neg = v
				} else if v := extract_json_string_field(cleaned, 'negative') {
					out_neg = v
				} else if v := extract_json_string_field(cleaned, 'prompt') {
					out_neg = v
				} else if !cleaned.starts_with('{') {
					out_neg = cleaned
				}
			}
			'variations' {
				if !cleaned.starts_with('{') {
					variations << cleaned
				}
			}
			'detect_regions' {
				if !cleaned.starts_with('{') {
					notes = cleaned
				}
			}
			else {
				if v := extract_json_string_field(cleaned, 'prompt') {
					out_prompt = v
				} else {
					unwrapped := unwrap_json_envelope(cleaned)
					if unwrapped.len > 0 {
						out_prompt = unwrapped
					}
				}
				if nv := extract_json_string_field(cleaned, 'notes') {
					notes = nv
				}
			}
		}
	}

	mut review_fields := ''
	if action in ['plan_edit', 'review_edit'] {
		if raw_cns.len == 0 && has_single_cn {
			raw_cns << raw_single_cn
		}
		norm := normalize_plan_edit(PlanEditRawInput{
			raw_steps:         raw_steps
			has_steps:         has_steps
			raw_cfg:           raw_cfg
			has_cfg:           has_cfg
			raw_strength:      raw_strength
			has_strength:      has_strength
			raw_sampler:       raw_sampler
			raw_scheduler:     raw_scheduler
			raw_clip_skip:     raw_clip_skip
			has_clip_skip:     has_clip_skip
			raw_guidance:      raw_guidance
			raw_edit_mode:     raw_edit_mode
			raw_mask_params:   raw_mask_params
			raw_controlnets:   raw_cns
			raw_loras:         raw_loras
			regions:           regions
			has_mask_shapes:    top_mask_shapes.len > 0
			has_composite_ops:  comp_ops.len > 0
			has_editor_ops:     editor_ops.len > 0
			has_sel_editor_ops: editor_ops_has_sel(editor_ops)
		}, ctx)
		edit_mode = norm.edit_mode
		regions = norm.regions
		mask_params_json = format_mask_params_json(norm.mask_params)
		sp_parts = norm.sp_parts
		cn_parts = norm.cn_parts
		cns_json = norm.cns_json
		loras_json = norm.loras_json
		if action == 'review_edit' {
			has_unfinished_wf := workflow_plan_has_unfinished(wf_steps)
			satisfied := if rev.pass_index >= rev.max_passes
				|| (!got_prompt && regions.len == 0 && comp_ops.len == 0 && editor_ops.len == 0
				&& !has_unfinished_wf) {
				true
			} else if has_unfinished_wf {
				false
			} else if has_satisfied {
				raw_satisfied
			} else {
				false
			}
			review_fields = ',"satisfied":${satisfied},"remaining_goal":${jstr(remaining_goal)}'
		}
	}

	mut var_json := []string{cap: variations.len}
	for va in variations {
		var_json << jstr(va)
	}
	mut reg_json := []string{cap: regions.len}
	for rg in regions {
		reg_json << '{"label":${jstr(rg.label)},"x1":${rg.x1:.4f},"y1":${rg.y1:.4f},"x2":${rg.x2:.4f},"y2":${rg.y2:.4f}}'
	}
	sr_json := if action in ['plan_edit', 'review_edit'] {
		format_save_references_json(save_refs)
	} else {
		''
	}
	co_json := if action in ['plan_edit', 'review_edit'] {
		format_composite_ops_json(comp_ops)
	} else {
		''
	}
	bi_out := if action in ['plan_edit', 'review_edit'] { base_image } else { '' }
	wp_json := if action in ['plan_edit', 'review_edit'] {
		format_workflow_plan_json(wf_steps)
	} else {
		''
	}
	csi_out := if action in ['plan_edit', 'review_edit'] { cur_step_idx } else { 0 }
	ms_json := if action in ['plan_edit', 'review_edit'] && !ctx.has_mask {
		format_mask_shapes_json(top_mask_shapes)
	} else {
		''
	}
	sd_flag := if action in ['plan_edit', 'review_edit'] {
		parse_skip_diffusion(dm)
	} else {
		false
	}
	ed_json := if action in ['plan_edit', 'review_edit'] {
		format_editor_ops_json(editor_ops)
	} else {
		''
	}
	return '{"ok":true,"action":${jstr(action)},"edit_mode":${jstr(edit_mode)},"prompt":${jstr(out_prompt)},"negative_prompt":${jstr(out_neg)},"variations":[${var_json.join(',')}],"suggested_params":{${sp_parts.join(',')}},"suggested_controlnet":{${cn_parts.join(',')}},"suggested_controlnets":[${cns_json}],"suggested_loras":[${loras_json}],"mask_params":${mask_params_json},"regions":[${reg_json.join(',')}],"mask_shapes":[${ms_json}],"base_image":${jstr(bi_out)},"save_references":[${sr_json}],"composite_ops":[${co_json}],"editor_ops":[${ed_json}],"skip_diffusion":${sd_flag},"workflow_plan":[${wp_json}],"current_step_index":${csi_out},"notes":${jstr(notes)}${review_fields}}'
}

fn build_prompt_assist_upstream_body_ex(model string, action string, ctx PromptAssistModelContext, prompt string, neg string, instruction string, target_label string, img_mime string, img_b64 string, orig_img_mime string, orig_img_b64 string, rev PromptAssistReviewCtx) string {
	sys_prompt := prompt_assist_system_prompt_ex(action, ctx, rev)
	mut user_text := strings.new_builder(256)
	user_text.write_string('Action: ${action}\n')
	if ctx.model_name.len > 0 {
		user_text.write_string('Target model: ${ctx.model_name}\n')
	}
	if ctx.arch.len > 0 {
		user_text.write_string('Architecture: ${ctx.arch}\n')
	}
	if action in ['plan_edit', 'review_edit'] {
		sched_list := if ctx.valid_schedulers.len > 0 {
			ctx.valid_schedulers.join(', ')
		} else {
			ctx.scheduler
		}
		usable_cns := usable_prompt_assist_controlnets(ctx)
		cn_list := if usable_cns.len > 0 {
			usable_cns.join(', ')
		} else {
			'none'
		}
		ready_list := if ctx.ready_preprocessors.len > 0 {
			ctx.ready_preprocessors.join(', ')
		} else {
			'none'
		}
		blocked_preprocs := unready_neural_preprocessors(ctx.ready_preprocessors)
		lora_list := if ctx.compatible_loras.len > 0 {
			ctx.compatible_loras.join(', ')
		} else {
			'none'
		}
		user_text.write_string('Distilled: ${ctx.is_distilled}\n')
		user_text.write_string('Recommended params: width=${ctx.width}, height=${ctx.height}, steps=${ctx.steps}, cfg_scale=${ctx.cfg_scale:.2f}, sampler=${ctx.sampler}, scheduler=${ctx.scheduler}\n')
		user_text.write_string('Valid schedulers: ${sched_list}\n')
		user_text.write_string('Supports clip_skip: ${ctx.supports_clip_skip}\n')
		user_text.write_string('Has mask: ${ctx.has_mask}\n')
		if ctx.auto_mask_active { user_text.write_string('Auto mask active: true\n') }
		user_text.write_string('Compatible ControlNets: ${cn_list}\n')
		user_text.write_string('Ready preprocessors: ${ready_list}\n')
		if blocked_preprocs.len > 0 {
			user_text.write_string('Unavailable preprocessors (DO NOT USE): ${blocked_preprocs.join(', ')}\n')
		}
		user_text.write_string('Compatible LoRAs: ${lora_list}\n')
	}
	if action == 'review_edit' {
		rem := if rev.max_passes > rev.pass_index { rev.max_passes - rev.pass_index } else { 0 }
		user_text.write_string('Pass: ${rev.pass_index}/${rev.max_passes} (${rem} remaining)\n')
		if rev.history.len > 0 {
			user_text.write_string('History: ${rev.history}\n')
		}
	}
	if action in ['plan_edit', 'review_edit'] && rev.original_prompt.len > 0 {
		user_text.write_string('Original prompt: ${rev.original_prompt}\n')
	}
	if prompt.len > 0 {
		if action == 'review_edit' {
			user_text.write_string('Current pass prompt: ${prompt}\n')
		} else {
			user_text.write_string('Prompt: ${prompt}\n')
		}
	}
	if neg.len > 0 {
		user_text.write_string('Negative prompt: ${neg}\n')
	}
	if instruction.len > 0 {
		user_text.write_string('Instruction: ${instruction}\n')
	}
	if action in ['plan_edit', 'review_edit'] {
		if rev.active_controlnets.len > 0 {
			user_text.write_string('Active ControlNets: ${rev.active_controlnets}\n')
		}
		if rev.named_refs_summary.len > 0 {
			user_text.write_string('Saved named references: ${rev.named_refs_summary}\n')
		}
		if rev.workflow_plan_summary.len > 0 {
			user_text.write_string('Current workflow plan:\n${rev.workflow_plan_summary}\n')
		}
		if rev.current_step_index > 0 {
			user_text.write_string('Current step index: ${rev.current_step_index}\n')
		}
		if rev.layer_stack_summary.len > 0 {
			user_text.write_string('${rev.layer_stack_summary}\n')
		}
		manifest := build_prompt_assist_image_manifest(action, img_b64, orig_img_b64, rev)
		if manifest.len > 0 {
			user_text.write_string(manifest)
		}
		if rev.chat_history.len > 0 {
			user_text.write_string('Conversation history:\n${rev.chat_history}\n')
		}
		if rev.user_feedback.len > 0 {
			user_text.write_string('Latest user correction: ${rev.user_feedback}\n')
		}
	}
	if target_label.len > 0 {
		user_text.write_string('Target label: ${target_label}\n')
	}
	if rev.strict_retry {
		user_text.write_string('IMPORTANT: Previous output was truncated. Output ONE MINIFIED single-line RFC 8259 JSON object with ZERO whitespace indentation, omit all empty/default fields, keep notes <= 25 words and composite_ops <= 3.\n')
	}
	user_content := build_prompt_assist_vision_content(action, user_text.str(), img_mime,
		img_b64, orig_img_mime, orig_img_b64, rev)
	model_field := if model.len > 0 { '"model":${jstr(model)},' } else { '' }
	temp_str := if rev.strict_retry { '0.1' } else { '0.4' }
	return '{${model_field}"temperature":${temp_str},"max_tokens":${prompt_assist_max_tokens},"stream":false,"reasoning_effort":"none","messages":[{"role":"system","content":${jstr(sys_prompt)}},{"role":"user","content":${user_content}}]}'
}

fn decode_chunked_body(raw string) !string {
	mut out := strings.new_builder(raw.len)
	mut pos := 0
	for {
		line_end := raw[pos..].index('\r\n') or {
			return error('malformed chunked HTTP response')
		}
		size_str := raw[pos..pos + line_end].all_before(';').trim_space()
		if size_str.len == 0 {
			return error('empty chunk size in upstream HTTP response')
		}
		mut chunk_len := 0
		for ch in size_str.to_lower().bytes() {
			chunk_len <<= 4
			if ch >= `0` && ch <= `9` {
				chunk_len |= int(ch - `0`)
			} else if ch >= `a` && ch <= `f` {
				chunk_len |= int(ch - `a`) + 10
			} else {
				return error('invalid chunk size digit in upstream HTTP response')
			}
			if chunk_len > prompt_assist_max_resp_bytes {
				return error('chunked response exceeds ${prompt_assist_max_resp_bytes} byte cap')
			}
		}
		pos += line_end + 2
		if chunk_len == 0 {
			if pos + 2 > raw.len {
				return error('truncated chunked HTTP response terminator')
			}
			if raw[pos..pos + 2] != '\r\n' {
				trailer_end := raw[pos..].index('\r\n\r\n') or {
					return error('malformed chunked HTTP response terminator')
				}
				_ = trailer_end
			}
			break
		}
		if chunk_len > prompt_assist_max_resp_bytes - out.len {
			return error('decoded chunked response exceeds ${prompt_assist_max_resp_bytes} byte cap')
		}
		if pos + chunk_len + 2 > raw.len {
			return error('truncated chunked HTTP response body')
		}
		if raw[pos + chunk_len..pos + chunk_len + 2] != '\r\n' {
			return error('malformed chunk terminator in upstream HTTP response')
		}
		out.write_string(raw[pos..pos + chunk_len])
		pos += chunk_len + 2
	}
	return out.str()
}

fn parse_strict_ascii_nonneg_i64(s string) !i64 {
	if s.len == 0 {
		return error('empty integer')
	}
	mut val := i64(0)
	for ch in s.bytes() {
		if ch < `0` || ch > `9` {
			return error('non-digit character in integer')
		}
		d := i64(ch - `0`)
		if val > (max_i64 - d) / 10 {
			return error('integer overflow')
		}
		val = val * 10 + d
	}
	return val
}

fn parse_http_response_status_and_body(raw string) !(int, string) {
	mut offset := 0
	for {
		hdr_rel := raw[offset..].index('\r\n\r\n') or {
			return error('malformed upstream HTTP response')
		}
		hdr := raw[offset..offset + hdr_rel]
		body_start := offset + hdr_rel + 4
		lines := hdr.split('\r\n')
		if lines.len == 0 {
			return error('malformed upstream HTTP status line')
		}
		parts := lines[0].split(' ')
		if parts.len < 2 {
			return error('malformed upstream HTTP status line')
		}
		code64 := parse_strict_ascii_nonneg_i64(parts[1]) or {
			return error('invalid upstream HTTP status code ${parts[1]}')
		}
		if code64 < 100 || code64 > 599 {
			return error('invalid upstream HTTP status code ${code64}')
		}
		code := int(code64)
		// Skip 1xx informational responses (e.g. 100 Continue).
		if code >= 100 && code < 200 {
			offset = body_start
			continue
		}
		mut is_chunked := false
		mut content_len := i64(-1)
		for ln in lines[1..] {
			colon := ln.index(':') or { continue }
			hk := ln[..colon].trim_space().to_lower()
			hv := ln[colon + 1..].trim_space().to_lower()
			if hk == 'transfer-encoding' && hv.contains('chunked') {
				is_chunked = true
			} else if hk == 'content-length' {
				if hv.len == 0 {
					return error('empty upstream Content-Length header')
				}
				cl := parse_strict_ascii_nonneg_i64(hv) or {
					return error('invalid upstream Content-Length header')
				}
				if content_len >= 0 && content_len != cl {
					return error('conflicting upstream Content-Length headers')
				}
				content_len = cl
			}
		}
		if is_chunked && content_len >= 0 {
			return error('conflicting upstream Transfer-Encoding and Content-Length headers')
		}
		raw_body := raw[body_start..]
		if is_chunked {
			decoded := decode_chunked_body(raw_body)!
			return code, decoded
		}
		if content_len > i64(prompt_assist_max_resp_bytes) {
			return error('upstream Content-Length ${content_len} exceeds ${prompt_assist_max_resp_bytes} byte cap')
		}
		if content_len >= 0 && i64(raw_body.len) < content_len {
			return error('truncated upstream HTTP body: got ${raw_body.len}, expected ${content_len}')
		}
		body := if content_len >= 0 && i64(raw_body.len) > content_len {
			raw_body[..int(content_len)]
		} else {
			raw_body
		}
		return code, body
	}
	return error('malformed upstream HTTP response')
}

struct DialTcpResult {
	conn &net.TcpConn = unsafe { nil }
	err  string
}

fn dial_tcp_with_timeout(addr string, timeout time.Duration) !&net.TcpConn {
	ch := chan DialTcpResult{cap: 1}
	spawn fn (a string, out chan DialTcpResult) {
		c := net.dial_tcp(a) or {
			out <- DialTcpResult{
				err: err.msg()
			}
			return
		}
		out <- DialTcpResult{
			conn: c
		}
	}(addr, ch)
	select {
		res := <-ch {
			if res.err.len > 0 || res.conn == unsafe { nil } {
				return error('upstream connect failed: ${res.err}')
			}
			return res.conn
		}
		timeout {
			spawn fn (out chan DialTcpResult) {
				late := <-out
				if late.conn != unsafe { nil } {
					mut c := late.conn
					c.close() or {}
				}
			}(ch)
			return error('upstream connect timed out')
		}
	}
	return error('upstream connect timed out')
}

fn call_prompt_assist_upstream(target PromptAssistUrl, api_key string, body string) !(int, string) {
	clean_key := validate_prompt_assist_api_key(api_key)!
	deadline_ns := time.sys_mono_now() + prompt_assist_timeout_ns
	mut req_sb := strings.new_builder(256 + body.len)
	req_sb.write_string('POST ${target.path} HTTP/1.1\r\n')
	req_sb.write_string('Host: ${target.host_header}\r\n')
	req_sb.write_string('Content-Type: application/json\r\n')
	req_sb.write_string('Content-Length: ${body.len}\r\n')
	req_sb.write_string('Accept-Encoding: identity\r\n')
	req_sb.write_string('Connection: close\r\n')
	if clean_key.len > 0 {
		req_sb.write_string('Authorization: Bearer ${clean_key}\r\n')
	}
	req_sb.write_string('\r\n')
	req_sb.write_string(body)
	req_wire := req_sb.str()

	// Dial the DNS-pinned IP literal directly to prevent DNS-rebinding TOCTOU.
	dial_addr := if target.is_v6 {
		'[${target.pinned_ip}]:${target.port}'
	} else {
		'${target.pinned_ip}:${target.port}'
	}
	mut conn := dial_tcp_with_timeout(dial_addr, prompt_assist_connect_timeout)!
	conn.set_read_timeout(60 * time.second)
	conn.set_write_timeout(10 * time.second)
	defer {
		conn.close() or {}
	}
	if target.scheme == 'https' {
		mut ssl_conn := ssl.new_ssl_conn(validate: true) or {
			return error('TLS verification init failed: ${err}')
		}
		defer {
			ssl_conn.shutdown() or {}
		}
		ssl_conn.connect(mut conn, target.host) or {
			return error('TLS handshake/certificate verification failed: ${err}')
		}
		ssl_conn.write_string(req_wire) or { return error('TLS write failed: ${err}') }
		raw_bytes, truncated := read_all_capped_ex(mut ssl_conn, prompt_assist_max_resp_bytes,
			deadline_ns)!
		if truncated {
			return error('upstream response exceeded ${prompt_assist_max_resp_bytes} byte cap')
		}
		return parse_http_response_status_and_body(raw_bytes.bytestr())
	}
	conn.write_string(req_wire) or { return error('upstream write failed: ${err}') }
	raw_bytes, truncated := read_all_capped_ex(mut conn, prompt_assist_max_resp_bytes, deadline_ns)!
	if truncated {
		return error('upstream response exceeded ${prompt_assist_max_resp_bytes} byte cap')
	}
	return parse_http_response_status_and_body(raw_bytes.bytestr())
}

fn extract_chat_completion_content_with_reason(upstream_json string) !(string, string) {
	dec := json2.decode[json2.Any](upstream_json) or {
		return error('upstream returned invalid JSON')
	}
	if dec !is map[string]json2.Any {
		return error('upstream response must be a JSON object')
	}
	root := dec.as_map()
	choices_any := root['choices'] or { return error('upstream response missing choices') }
	if choices_any !is []json2.Any {
		return error('upstream choices must be an array')
	}
	choices := choices_any.as_array()
	if choices.len == 0 {
		return error('upstream returned empty choices')
	}
	if choices[0] !is map[string]json2.Any {
		return error('upstream choice must be a JSON object')
	}
	c0 := choices[0].as_map()
	finish_reason := if fr := c0['finish_reason'] {
		if fr !is json2.Null { fr.str().trim_space().to_lower() } else { '' }
	} else {
		''
	}
	msg_any := c0['message'] or { return error('upstream choice missing message') }
	if msg_any !is map[string]json2.Any {
		return error('upstream choice message must be a JSON object')
	}
	msg := msg_any.as_map()
	reasoning_str := if rc := msg['reasoning_content'] {
		if rc !is json2.Null { rc.str() } else { '' }
	} else {
		''
	}
	content := msg['content'] or { return error('upstream message missing content') }
	content_str := if content is json2.Null { '' } else { content.str() }
	if content_str.trim_space().len == 0 {
		if finish_reason == 'length' {
			return error('upstream hit max_tokens before emitting content')
		}
		if reasoning_str.trim_space().len > 0 {
			return error('upstream returned empty content (reasoning exhausted)')
		}
		return error('upstream returned empty content')
	}
	return content_str, finish_reason
}

fn (mut h Handler) handle_image_prompt_assist_status(req http.Request) http.Response {
	if req.method != .get {
		return image_err_resp(.method_not_allowed, 'GET required on /v1/image/prompt-assist/status', 'method_not_allowed')
	}
	url, model, _, _ := read_prompt_assist_config()
	configured := url.len > 0
	return image_json_resp(.ok, '{"configured":${configured},"model":${jstr(model)},"supports_vision":true}')
}

fn (mut h Handler) handle_image_prompt_assist(req http.Request) http.Response {
	if req.method != .post {
		return image_err_resp(.method_not_allowed, 'POST required on /v1/image/prompt-assist', 'method_not_allowed')
	}
	url, model, api_key, allow_nets := read_prompt_assist_config()
	if url.len == 0 {
		return image_err_resp(.service_unavailable, 'Prompt assist is not configured (set --prompt-assist-url or ES_PROMPT_ASSIST_URL)', 'prompt_assist_unconfigured')
	}
	target := validate_prompt_assist_url_with_policy(url, allow_nets) or {
		return image_err_resp(.service_unavailable, 'Configured prompt assist URL rejected: ${err.msg()}', 'prompt_assist_invalid_url')
	}
	m := decode_json_object(req.data) or {
		return image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	action := (if v := m['action'] { v.str() } else { 'enhance' }).trim_space().to_lower()
	if action !in ['enhance', 'negative', 'describe', 'variations', 'plan_edit', 'review_edit',
		'detect_regions'] {
		return image_err_resp(.bad_request, 'unsupported prompt-assist action: ${action}', 'invalid_action')
	}
	prompt := if v := m['prompt'] { v.str() } else { '' }
	neg := if v := m['negative_prompt'] { v.str() } else { '' }
	arch := if v := m['arch'] { v.str() } else { '' }
	req_model := if v := m['model'] { v.str() } else { '' }
	instruction := if v := m['instruction'] { v.str() } else { '' }
	target_label := if v := m['target_label'] { v.str() } else { '' }
	mut has_mask := false
	if v := m['has_mask'] {
		if v is bool {
			has_mask = v
		} else if v !is json2.Null {
			return image_err_resp(.bad_request, 'has_mask must be a boolean', 'invalid_has_mask')
		}
	}
	mut auto_mask_active := false
	if v := m['auto_mask_active'] {
		if v is bool {
			auto_mask_active = v
		} else if v !is json2.Null {
			return image_err_resp(.bad_request, 'auto_mask_active must be a boolean', 'invalid_auto_mask_active')
		}
	}
	mut client_cns := []string{}
	if v := m['available_controlnets'] {
		if v is []json2.Any {
			for item in v.as_array() {
				if client_cns.len >= prompt_assist_max_controlnets {
					break
				}
				if item is string {
					client_cns << item
				} else if item is map[string]json2.Any {
					im := item.as_map()
					if nv := im['name'] {
						if nv is string {
							client_cns << nv
						}
					}
				}
			}
		} else if v !is json2.Null {
			return image_err_resp(.bad_request, 'available_controlnets must be an array', 'invalid_available_controlnets')
		}
	}
	mut client_loras := []string{}
	if v := m['available_loras'] {
		if v is []json2.Any {
			for item in v.as_array() {
				if client_loras.len >= prompt_assist_max_loras {
					break
				}
				if item is string {
					client_loras << item
				} else if item is map[string]json2.Any {
					im := item.as_map()
					if nv := im['name'] {
						if nv is string {
							client_loras << nv
						}
					}
				}
			}
		} else if v !is json2.Null {
			return image_err_resp(.bad_request, 'available_loras must be an array', 'invalid_available_loras')
		}
	}
	if prompt.len > prompt_assist_max_prompt_len {
		return image_err_resp(.bad_request, 'prompt exceeds ${prompt_assist_max_prompt_len} byte limit', 'prompt_too_long')
	}
	if neg.len > prompt_assist_max_neg_len {
		return image_err_resp(.bad_request, 'negative_prompt exceeds ${prompt_assist_max_neg_len} byte limit', 'negative_prompt_too_long')
	}
	if arch.len > prompt_assist_max_arch_len {
		return image_err_resp(.bad_request, 'arch exceeds ${prompt_assist_max_arch_len} byte limit', 'arch_too_long')
	}
	if req_model.len > prompt_assist_max_model_len {
		return image_err_resp(.bad_request, 'model exceeds ${prompt_assist_max_model_len} byte limit', 'model_too_long')
	}
	if instruction.len > prompt_assist_max_instruction_len {
		return image_err_resp(.bad_request, 'instruction exceeds ${prompt_assist_max_instruction_len} byte limit', 'instruction_too_long')
	}
	if target_label.len > prompt_assist_max_label_len {
		return image_err_resp(.bad_request, 'target_label exceeds ${prompt_assist_max_label_len} byte limit', 'target_label_too_long')
	}
	mut orig_prompt := ''
	if opv := m['original_prompt'] {
		if opv !is json2.Null {
			orig_prompt = opv.str()
		}
	}
	if orig_prompt.len > prompt_assist_max_prompt_len {
		return image_err_resp(.bad_request, 'original_prompt exceeds ${prompt_assist_max_prompt_len} byte limit', 'original_prompt_too_long')
	}
	raw_img := if v := m['image_b64'] { v.str() } else { '' }
	img_mime, img_b64 := strip_and_validate_image_b64(raw_img) or {
		return image_err_resp(.bad_request, err.msg(), 'invalid_image_b64')
	}
	raw_orig_img := if v := m['original_image_b64'] { v.str() } else { '' }
	orig_img_mime, orig_img_b64 := strip_and_validate_image_b64(raw_orig_img) or {
		return image_err_resp(.bad_request, err.msg(), 'invalid_original_image_b64')
	}
	raw_mask_img := if v := m['mask_b64'] { v.str() } else { '' }
	mask_mime, mask_b64 := strip_and_validate_image_b64(raw_mask_img) or {
		return image_err_resp(.bad_request, err.msg(), 'invalid_mask_b64')
	}
	mut ref_mimes := []string{}
	mut ref_b64s := []string{}
	mut ref_labels := []string{}
	if rv := m['reference_images_b64'] {
		ref_mimes, ref_b64s, ref_labels = parse_prompt_assist_ref_images_dedup(rv) or {
			return image_err_resp(.bad_request, err.msg(), 'invalid_reference_images_b64')
		}
	}
	mut active_cns := ''
	if acv := m['active_controlnets'] {
		active_cns = parse_prompt_assist_active_cns(acv) or {
			return image_err_resp(.bad_request, err.msg(), 'invalid_active_controlnets')
		}
	}
	mut named_refs_summary := ''
	if nrv := m['named_references'] {
		nr_sum, nr_mimes, nr_b64s, nr_labels := parse_prompt_assist_named_refs_ex(nrv, ref_mimes,
			ref_b64s, ref_labels) or {
			return image_err_resp(.bad_request, err.msg(), 'invalid_named_references')
		}
		named_refs_summary = nr_sum
		ref_mimes = nr_mimes.clone()
		ref_b64s = nr_b64s.clone()
		ref_labels = nr_labels.clone()
	}
	mut wf_summary := ''
	if wpv := m['workflow_plan'] {
		wf_summary = parse_prompt_assist_workflow_plan_input(wpv) or {
			return image_err_resp(.bad_request, err.msg(), 'invalid_workflow_plan')
		}
	}
	mut history := ''
	if hv := m['history'] {
		history = normalize_prompt_assist_history(hv) or {
			return image_err_resp(.bad_request, err.msg(), 'invalid_history')
		}
	}
	mut chat_history := ''
	if chv := m['chat_history'] {
		chat_history = normalize_prompt_assist_chat_history(chv) or {
			return image_err_resp(.bad_request, err.msg(), 'invalid_chat_history')
		}
	}
	mut user_feedback := ''
	if ufv := m['user_feedback'] {
		if ufv is string {
			user_feedback = ufv.trim_space()
		} else if ufv !is json2.Null {
			return image_err_resp(.bad_request, 'user_feedback must be a string', 'invalid_user_feedback')
		}
	}
	if user_feedback.len > prompt_assist_max_instruction_len {
		return image_err_resp(.bad_request, 'user_feedback exceeds ${prompt_assist_max_instruction_len} byte limit', 'user_feedback_too_long')
	}
	mut pass_index := 1
	if v := m['pass_index'] {
		if json_is_numeric(v) {
			pass_index = clamp_int(v.int(), 1, 50)
		}
	}
	mut max_passes := 8
	if v := m['max_passes'] {
		if json_is_numeric(v) {
			max_passes = clamp_int(v.int(), 1, 50)
		}
	}
	mut current_step_index := 0
	if v := m['current_step_index'] {
		if json_is_numeric(v) {
			csi := v.int()
			current_step_index = if csi < 0 { 0 } else { csi }
		}
	}
	rev := PromptAssistReviewCtx{
		pass_index:            pass_index
		max_passes:            max_passes
		has_orig_image:        img_b64.len > 0 && orig_img_b64.len > 0
		history:               history.trim_space()
		original_prompt:       orig_prompt.trim_space()
		chat_history:          chat_history
		user_feedback:         user_feedback
		active_controlnets:    active_cns
		named_refs_summary:    named_refs_summary
		workflow_plan_summary: wf_summary
		current_step_index:    current_step_index
		layer_stack_summary:   parse_layer_stack_from_map(m)
		mask_mime:             mask_mime
		mask_b64:              mask_b64
		ref_mimes:             ref_mimes
		ref_b64s:              ref_b64s
		ref_labels:            ref_labels
	}
	if action in ['describe', 'detect_regions'] && img_b64.len == 0 {
		return image_err_resp(.bad_request, '${action} action requires image_b64', 'missing_image_b64')
	}
	ctx := PromptAssistModelContext{...resolve_prompt_assist_model_context(req_model, arch, has_mask, client_cns, client_loras), auto_mask_active: auto_mask_active}
	// Strictly ignore any URL/endpoint field present in request body (SSRF defense).
	upstream_body := build_prompt_assist_upstream_body_ex(model, action, ctx, prompt, neg,
		instruction, target_label, img_mime, img_b64, orig_img_mime, orig_img_b64, rev)
	status, resp_body := call_prompt_assist_upstream(target, api_key, upstream_body) or {
		return image_err_resp(.bad_gateway, 'Prompt assist upstream failed: ${err.msg()}', 'prompt_assist_upstream_error')
	}
	if status < 200 || status >= 300 {
		err_code := extract_upstream_error_code(resp_body)
		msg := if err_code.len > 0 {
			'Prompt assist upstream returned HTTP ${status} (code=${err_code})'
		} else {
			'Prompt assist upstream returned HTTP ${status}'
		}
		return image_err_resp(.bad_gateway, msg, 'prompt_assist_upstream_status')
	}
	content, finish_reason := extract_chat_completion_content_with_reason(resp_body) or {
		return image_err_resp(.bad_gateway, err.msg(), 'prompt_assist_parse_error')
	}
	mut formatted := format_prompt_assist_response_ex(action, content, prompt, neg, ctx, rev)
	if action in ['plan_edit', 'review_edit'] && formatted.contains('"ok":false') {
		eprintln('[prompt-assist] retrying once action=${action} finish_reason=${finish_reason}')
		retry_rev := PromptAssistReviewCtx{
			...rev
			strict_retry: true
		}
		retry_body := build_prompt_assist_upstream_body_ex(model, action, ctx, prompt, neg,
			instruction, target_label, img_mime, img_b64, orig_img_mime, orig_img_b64, retry_rev)
		mut r_content := ''
		if r_status, r_resp := call_prompt_assist_upstream(target, api_key, retry_body) {
			if r_status >= 200 && r_status < 300 {
				if rc, _ := extract_chat_completion_content_with_reason(r_resp) {
					r_content = rc
					formatted = format_prompt_assist_response_ex(action, rc, prompt, neg, ctx, retry_rev)
				}
			}
		}
		if formatted.contains('"ok":false') {
			if repaired := try_repair_prompt_assist_responses(action, r_content, content, prompt, neg, ctx, retry_rev, rev) {
				formatted = repaired
			}
		}
	}
	return image_json_resp(.ok, formatted)
}
