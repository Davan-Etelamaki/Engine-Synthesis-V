module server

import cognition
import encoding.utf8
import io
import json2
import kv
import model
import multimodal
import net.http
import scheduler
import strings
import substrate
import sync.stdatomic
import time
import tokenizer

fn parse_tools(req_map map[string]json2.Any) []tokenizer.ChatTool {
	mut out := []tokenizer.ChatTool{}
	tools_any := req_map['tools'] or { return out }
	for item in tools_any.as_array() {
		tm := item.as_map()
		ttype := (tm['type'] or { json2.Any('function') }).str()
		fn_map := (tm['function'] or { json2.Any(map[string]json2.Any{}) }).as_map()
		raw_name := (fn_map['name'] or { json2.Any('') }).str()
		name := sanitize_control_text_boundary(raw_name).sanitized.trim_space()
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

const image_detail_low_max_pixels = 512 * 512

pub struct MediaAttachment {
pub:
	kind       string // 'image' | 'video'
	url        string
	frame_urls []string
	fps        f32 = 2.0
	detail     string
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

fn parse_video_fps_opt(m map[string]json2.Any, default_fps f32) f32 {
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

fn extract_media_attachment(pm map[string]json2.Any) ?MediaAttachment {
	return extract_media_attachment_with_fps(pm, f32(2.0))
}

fn extract_media_attachment_with_fps(pm map[string]json2.Any, default_fps f32) ?MediaAttachment {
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
						url:    if data.len > 0 { 'data:${mt};base64,${data}' } else { 'data:${mt};base64,' }
						detail: top_detail
					}
				}
				if stype == 'url' {
					return MediaAttachment{ kind: 'image', url: (sm['url'] or { json2.Any('') }).str().trim_space(), detail: top_detail }
				}
			}
			if iu := pm['image_url'] {
				match iu {
					string { return MediaAttachment{ kind: 'image', url: iu.trim_space(), detail: top_detail } }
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

fn is_audio_content_part_type(ptype string) bool {
	p := ptype.trim_space().to_lower()
	return p == 'audio_url' || p == 'input_audio' || p == 'audio'
}

fn is_media_content_part_type(ptype string) bool {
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

fn parse_messages_with_media_validated(req_map map[string]json2.Any) !([]tokenizer.ChatMessage, []MediaAttachment) {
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
					id:        sanitize_utf8((tcm['id'] or { json2.Any('') }).str())
					call_type: (tcm['type'] or { json2.Any('function') }).str()
					name:      sanitize_utf8((fnm['name'] or { json2.Any('') }).str())
					arguments: sanitize_utf8(args_str)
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
					content_str = sanitize_utf8(c_any)
				}
				[]json2.Any {
					mut csb := strings.new_builder(128)
					for part in c_any {
						match part {
							string {
								csb.write_string(sanitize_utf8(part))
							}
							else {
								pm := part.as_map()
								ptype := (pm['type'] or { json2.Any('text') }).str()
								if ptype == 'text' || ptype == 'input_text' {
									csb.write_string(sanitize_utf8((pm['text'] or { json2.Any('') }).str()))
								} else if is_audio_content_part_type(ptype) {
									return error('unsupported_feature: audio input (${ptype}) is not supported')
								} else if att := extract_media_attachment_with_fps(pm, req_video_fps) {
									multimodal.validate_media_role(role)!
									midx := media.len
									media << att
									csb.write_string('<|esv_media_${midx}|>')
								} else if is_media_content_part_type(ptype) {
									multimodal.validate_media_role(role)!
								}
							}
						}
					}
					content_str = csb.str()
				}
				else {
					content_str = sanitize_utf8(c_any.str())
				}
			}
		}
		mut reasoning_str := ''
		if rc_any := mm['reasoning_content'] {
			reasoning_str = sanitize_utf8(json_any_non_null_str(rc_any))
		}
		if reasoning_str.len == 0 {
			if r_any := mm['reasoning'] {
				reasoning_str = sanitize_utf8(json_any_non_null_str(r_any))
			}
		}
		tool_call_id_str := if tcid_any := mm['tool_call_id'] {
			sanitize_utf8(json_any_non_null_str(tcid_any))
		} else {
			''
		}
		name_str := if name_any := mm['name'] {
			sanitize_utf8(json_any_non_null_str(name_any))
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

fn parse_messages_with_media(req_map map[string]json2.Any) ([]tokenizer.ChatMessage, []MediaAttachment) {
	return parse_messages_with_media_validated(req_map) or {
		eprintln('[engine-synthesis] warning: parse_messages_with_media failed: ${err}')
		return []tokenizer.ChatMessage{}, []MediaAttachment{}
	}
}

fn parse_messages(req_map map[string]json2.Any) []tokenizer.ChatMessage {
	msgs, _ := parse_messages_with_media(req_map)
	return msgs
}

pub fn build_image_tokens_and_spans(enc &multimodal.EncodedImageTokens, v_start u32, v_end u32, merge int, is_pixtral bool, img_break u32, base_pos int) ([]u32, []model.ImageEmbedSpan) {
	mut out_ids := []u32{}
	mut spans := []model.ImageEmbedSpan{}
	if v_start != 0 {
		out_ids << v_start
	}
	mh := if merge > 1 && enc.grid_h >= merge && (enc.grid_h / merge) * (enc.grid_w / merge) * enc.grid_t == enc.num_tokens {
		enc.grid_h / merge
	} else {
		enc.grid_h
	}
	mw := if merge > 1 && enc.grid_w >= merge && (enc.grid_h / merge) * (enc.grid_w / merge) * enc.grid_t == enc.num_tokens {
		enc.grid_w / merge
	} else {
		enc.grid_w
	}
	all_syn := multimodal.image_synthetic_token_ids(enc.img_hash, enc.num_tokens)
	if is_pixtral && img_break > 0 && mh > 1 && mw > 0 && mh * mw == enc.num_tokens && enc.hidden_size > 0 && enc.embeds_f16.len >= enc.num_tokens * enc.hidden_size {
		row_elems := mw * enc.hidden_size
		for r := 0; r < mh; r++ {
			span_start := base_pos + out_ids.len
			tok_lo := r * mw
			tok_hi := tok_lo + mw
			out_ids << all_syn[tok_lo..tok_hi]
			emb_lo := r * row_elems
			emb_hi := emb_lo + row_elems
			spans << model.ImageEmbedSpan{
				start_pos:  span_start
				num_tokens: mw
				grid_t:     enc.grid_t
				grid_h:     1
				grid_w:     mw
				embeds_f16: enc.embeds_f16[emb_lo..emb_hi].clone()
				img_hash:   enc.img_hash
			}
			if r + 1 < mh {
				out_ids << img_break
			}
		}
	} else {
		span_start := base_pos + out_ids.len
		out_ids << all_syn
		spans << model.ImageEmbedSpan{
			start_pos:  span_start
			num_tokens: enc.num_tokens
			grid_t:     enc.grid_t
			grid_h:     mh
			grid_w:     mw
			embeds_f16: enc.embeds_f16
			img_hash:   enc.img_hash
		}
	}
	out_ids << v_end
	return out_ids, spans
}

pub fn (mut h Handler) prepare_multimodal_tokens(prompt string, media []MediaAttachment) !([]u32, []model.ImageEmbedSpan) {
	if media.len == 0 {
		return h.encode_prompt(prompt), []model.ImageEmbedSpan{}
	}
	if h.opts.model == unsafe { nil } || !h.opts.model.has_vision_encoder() {
		return error('Vision input provided, but this model has no active vision encoder')
	}
	v_start, _v_img, v_end := h.opts.model.vision_token_ids()
	merge := h.opts.model.vision_spatial_merge_size()
	is_pixtral, img_break := h.opts.model.vision_pixtral_break_config()
	mut out_ids := []u32{}
	mut spans := []model.ImageEmbedSpan{}
	mut cursor := 0
	for idx, att in media {
		if att.url.len == 0 && att.frame_urls.len == 0 {
			return error('Empty ${att.kind} URL at attachment index ${idx}')
		}
		marker := '<|esv_media_${idx}|>'
		if pos := prompt.index_after(marker, cursor) {
			if pos > cursor {
				out_ids << h.encode_prompt(prompt[cursor..pos])
			}
			cursor = pos + marker.len
		}
		if att.kind == 'video' {
			v_urls := if att.frame_urls.len > 0 { att.frame_urls } else { [att.url] }
			v_fps := if att.fps > 0.0 { att.fps } else { f32(2.0) }
			venc := h.opts.model.encode_video_frames_gpu(v_urls, v_fps)!
			if h.kernel_watchdog != unsafe { nil } {
				h.kernel_watchdog.record_vision_call()
			}
			for f_idx, frame in venc.frames {
				if f_idx < venc.timestamp_tags.len && venc.timestamp_tags[f_idx].len > 0 {
					out_ids << h.encode_prompt(venc.timestamp_tags[f_idx])
				}
				frame_ids, frame_spans := build_image_tokens_and_spans(&frame, v_start, v_end, merge, is_pixtral, img_break, out_ids.len)
				out_ids << frame_ids
				spans << frame_spans
			}
		} else {
			// The encoder fetches/decodes the URL once and registers the resulting
			// embedding + SHA-256 cache entry itself (insert_embeds_with_sha256). Raw-cache
			// insertion is intentionally not required here: it duplicated the base64
			// fetch/decode and made auxiliary cache capacity a fatal request error.
			mut prev_max_px := 0
			mut adjusted_px := false
			if att.detail == 'low' && h.opts.model.vision_enc != unsafe { nil } {
				prev_max_px = h.opts.model.vision_enc.vcfg.max_pixels
				low_cap := if h.opts.model.vision_enc.vcfg.min_pixels > image_detail_low_max_pixels {
					h.opts.model.vision_enc.vcfg.min_pixels
				} else {
					image_detail_low_max_pixels
				}
				if prev_max_px == 0 || prev_max_px > low_cap {
					unsafe {
						mut px_ptr := &int(&h.opts.model.vision_enc.vcfg.max_pixels)
						*px_ptr = low_cap
					}
					adjusted_px = true
				}
			}
			enc := h.opts.model.encode_image_url(att.url) or {
				if adjusted_px && h.opts.model.vision_enc != unsafe { nil } {
					unsafe {
						mut px_ptr := &int(&h.opts.model.vision_enc.vcfg.max_pixels)
						*px_ptr = prev_max_px
					}
				}
				return err
			}
			if adjusted_px && h.opts.model.vision_enc != unsafe { nil } {
				unsafe {
					mut px_ptr := &int(&h.opts.model.vision_enc.vcfg.max_pixels)
					*px_ptr = prev_max_px
				}
			}
			if h.kernel_watchdog != unsafe { nil } {
				h.kernel_watchdog.record_vision_call()
			}
			img_ids, img_spans := build_image_tokens_and_spans(&enc, v_start, v_end, merge, is_pixtral, img_break, out_ids.len)
			out_ids << img_ids
			spans << img_spans
		}
	}
	if cursor < prompt.len {
		out_ids << h.encode_prompt(prompt[cursor..])
	}
	cfg := h.cfg_store.snapshot()
	if spans.len > 0 && cfg.max_seq_len > 0 && out_ids.len > cfg.max_seq_len {
		return apply_leave_out_image_eviction_with_start(out_ids, spans, 0, cfg.max_seq_len, v_start != 0)
	}
	return out_ids, spans
}

fn extract_grammar_spec(req_map map[string]json2.Any) !string {
	if g := req_map['grammar'] {
		s := g.str().trim_space()
		if s.len > 0 {
			return s
		}
	}
	if gg := req_map['guided_grammar'] {
		s := gg.str().trim_space()
		if s.len > 0 {
			return s
		}
	}
	if gc := req_map['guided_choice'] {
		arr := gc.as_array()
		if arr.len > 0 {
			mut alts := []string{cap: arr.len}
			for item in arr {
				alts << jstr(item.str())
			}
			return 'root ::= ${alts.join(' | ')}'
		}
	}
	if gr := req_map['guided_regex'] {
		s := gr.str().trim_space()
		if s.len > 0 {
			return cognition.regex_to_gbnf(s)!
		}
	}
	if so := req_map['structured_outputs'] {
		sm := so.as_map()
		if sg := sm['grammar'] {
			s := sg.str().trim_space()
			if s.len > 0 {
				return s
			}
		}
		if sc := sm['choice'] {
			arr := sc.as_array()
			if arr.len > 0 {
				mut alts := []string{cap: arr.len}
				for item in arr {
					alts << jstr(item.str())
				}
				return 'root ::= ${alts.join(' | ')}'
			}
		}
		if sr := sm['regex'] {
			s := sr.str().trim_space()
			if s.len > 0 {
				return cognition.regex_to_gbnf(s)!
			}
		}
	}
	return ''
}

fn parse_sampler_params(req_map map[string]json2.Any) cognition.SamplerParams {
	mut p := cognition.SamplerParams{}
	if v := req_map['temperature'] {
		if f := parse_finite_f32_any(v) { p.temperature = f }
	}
	if v := req_map['top_p'] {
		if f := parse_finite_f32_any(v) { p.top_p = f }
	}
	if 'top_p' !in req_map {
		if v := req_map['typical_p'] {
			if f := parse_finite_f32_any(v) { p.top_p = f }
		}
	}
	if v := req_map['top_k'] {
		if n := parse_strict_int_any(v) { p.top_k = n }
	}
	if v := req_map['min_p'] {
		if f := parse_finite_f32_any(v) { p.min_p = f }
	}
	if v := req_map['repetition_penalty'] {
		if f := parse_finite_f32_any(v) { p.repetition_penalty = f }
	}
	if v := req_map['presence_penalty'] {
		if f := parse_finite_f32_any(v) { p.presence_penalty = f }
	}
	if v := req_map['frequency_penalty'] {
		if f := parse_finite_f32_any(v) { p.frequency_penalty = f }
	}
	if v := req_map['seed'] {
		if s := parse_strict_i64_any(v) { p.seed = s }
	}
	mut has_max_toks := false
	for mk in ['max_tokens', 'max_completion_tokens', 'max_new_tokens'] {
		if !has_max_toks {
			if v := req_map[mk] {
				if n := parse_strict_int_any(v) {
					p.max_tokens = n
					has_max_toks = true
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
	return cognition.normalize_sampler_params(p)
}

fn (mut h Handler) encode_prompt(prompt string) []u32 {
	if tok := h.tok {
		// R-9: the request path must never mutate the tokenizer. `word_cache` lives
		// inside the shared BpeTokenizer (every `?BpeTokenizer` copy aliases the same
		// map), and `encode` writes into it, so two request threads — or a request
		// thread and the owner loop's lane — encoding concurrently raced on an
		// unsynchronised map. `encode_readonly` runs the same BPE walk and reads the
		// cache without writing it, which makes the tokenizer immutable after
		// `new_handler` boot for every threaded path. Consequence priced in: the memo
		// stays cold in server mode, so a cold-word prompt pays the merge work it
		// would have cached. If a profile ever puts tokenisation on the critical
		// path, the fix is a boot-warmed or per-thread cache, not a lock here.
		ids := tok.encode_readonly(prompt)
		if ids.len > 0 {
			return ids
		}
	}
	// Fallback deterministic byte-ID mapping when no tokenizer.json is loaded.
	mut ids := []u32{cap: prompt.len}
	for b in prompt.bytes() {
		ids << u32(b) + 1
	}
	return ids
}

fn find_tool_schema_json(offered_tools []tokenizer.ChatTool, name string) string {
	for t in offered_tools {
		if t.function.name == name {
			return t.function.parameters
		}
	}
	return ''
}

fn encode_tool_call_json_with_schema(tc cognition.ParsedToolCall, idx int, call_id string, schema_json string) string {
	args_json := cognition.normalize_tool_args_json(tc.args, schema_json)
	return '{"index":${idx},"id":${jstr(call_id)},"type":"function","function":{"name":${jstr(tc.name)},"arguments":${jstr(args_json)}}}'
}

fn encode_tool_call_json(tc cognition.ParsedToolCall, idx int, call_id string) string {
	return encode_tool_call_json_with_schema(tc, idx, call_id, '')
}

fn extract_template_json(req_map map[string]json2.Any) (string, string) {
	mut tools_json := ''
	if ta := req_map['tools'] {
		match ta {
			[]json2.Any {
				if ta.len > 0 {
					tools_json = ta.json_str()
				}
			}
			else {}
		}
	}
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
	if response_format_json.len == 0 {
		if gj := req_map['guided_json'] {
			gj_str := match gj {
				string { gj }
				else { gj.json_str() }
			}
			if gj_str.trim_space().len > 0 {
				response_format_json = '{"type":"json_schema","json_schema":{"name":"guided","schema":${gj_str}}}'
			}
		} else if so := req_map['structured_outputs'] {
			sm := so.as_map()
			if sj := sm['json'] {
				sj_str := match sj {
					string { sj }
					else { sj.json_str() }
				}
				if sj_str.trim_space().len > 0 {
					response_format_json = '{"type":"json_schema","json_schema":{"name":"structured","schema":${sj_str}}}'
				}
			}
		}
	}
	return tools_json, response_format_json
}

fn parse_logit_bias(req_map map[string]json2.Any) map[int]f32 {
	mut out := map[int]f32{}
	if lb := req_map['logit_bias'] {
		lb_map := lb.as_map()
		for k, v in lb_map {
			ks := k.trim_space()
			if ks.len == 0 {
				continue
			}
			tid := ks.int()
			if tid > 0 || ks == '0' {
				out[tid] = v.f32()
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

fn (h &Handler) parse_logit_bias_with_text(req_map map[string]json2.Any) map[int]f32 {
	mut out := parse_logit_bias(req_map)
	if h.vocab_strs.len == 0 {
		return out
	}
	if lb := req_map['logit_bias'] {
		mut text_bias := map[string]f32{}
		for k, v in lb.as_map() {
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
			if !all_digits {
				text_bias[ks] = v.f32()
			}
		}
		if text_bias.len > 0 {
			for rb in cognition.resolve_text_logit_bias(text_bias, h.vocab_strs, f32(100.0)) {
				out[rb.token_id] = rb.bias
			}
		}
	}
	return out
}

fn parse_logprobs_opts(req_map map[string]json2.Any) (bool, int) {
	mut want := false
	mut top_n := 0
	if lp := req_map['logprobs'] {
		match lp {
			bool {
				want = lp
			}
			int {
				if lp > 0 {
					want = true
					top_n = lp
				}
			}
			f64 {
				if lp > 0 {
					want = true
					top_n = int(lp)
				}
			}
			else {}
		}
	}
	if tlp := req_map['top_logprobs'] {
		n := tlp.int()
		if n > 0 {
			want = true
			top_n = n
		}
	}
	if top_n > 20 {
		top_n = 20
	}
	return want, top_n
}

fn parse_weight_edits_from_req(req_map map[string]json2.Any) []model.EphemeralUnitEdit {
	if we := req_map['weight_edits'] {
		return model.parse_ephemeral_edits_any(we)
	}
	return []model.EphemeralUnitEdit{}
}

fn build_template_controller(tools_json string, response_format_json string, enable_thinking bool) ?cognition.DynamicTemplateController {
	if tools_json.len == 0 && response_format_json.len == 0 {
		return none
	}
	mut ctrl := cognition.new_dynamic_template_controller(map[string]cognition.ResponseTemplate{})
	mut added := 0
	if tools_json.len > 0 {
		added += ctrl.register_from_json(tools_json)
	}
	mut auto_schema_name := ''
	if response_format_json.len > 0 {
		rf_templates := cognition.parse_tools_to_templates(response_format_json)
		for k, v in rf_templates {
			ctrl.register(v)
			added++
			if auto_schema_name.len == 0 && response_format_json.contains('"json_schema"') {
				auto_schema_name = k
			}
		}
	}
	if added == 0 {
		return none
	}
	ctrl.set_thinking_enabled(enable_thinking)
	if auto_schema_name.len > 0 {
		ctrl.set_auto_activate(auto_schema_name)
		if !enable_thinking {
			ctrl.activate(auto_schema_name)
		}
	}
	return ctrl
}

fn (mut h Handler) advance_template_fast_forward(mut tpl_ctrl cognition.DynamicTemplateController, delta string) (string, []u32) {
	if delta.len == 0 {
		return '', []u32{}
	}
	if tpl_ctrl.active {
		tpl_ctrl.advance_after_model_token(delta)
	} else {
		_ = tpl_ctrl.on_text_emitted(delta)
	}
	if tpl_ctrl.active {
		ff := tpl_ctrl.next_fast_forward_chunk()
		if ff.len > 0 {
			ff_toks := h.encode_prompt(ff)
			return ff, ff_toks
		}
	}
	return '', []u32{}
}

fn parse_decode_mode_opt(req_map map[string]json2.Any) !string {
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

fn parse_request_budget_extras(req_map map[string]json2.Any, logit_bias map[int]f32, want_logprobs bool, top_logprobs int) !RequestForwardExtras {
	decode_mode := parse_decode_mode_opt(req_map)!
	mut min_toks := 0
	if mv := req_map['min_tokens'] {
		if !(mv is json2.Null) {
			min_toks = parse_strict_int_any(mv) or {
				return error('min_tokens must be an integer')
			}
		}
	}
	if min_toks < 0 {
		min_toks = 0
	}
	mut n_branches := 1
	if nv := req_map['n'] {
		if !(nv is json2.Null) {
			n_branches = parse_strict_int_any(nv) or {
				return error('n must be an integer')
			}
		}
	}
	if n_branches < 1 {
		n_branches = 1
	}
	mut best_of := 1
	if bv := req_map['best_of'] {
		if !(bv is json2.Null) {
			best_of = parse_strict_int_any(bv) or {
				return error('best_of must be an integer')
			}
		}
	}
	if best_of < 1 {
		best_of = 1
	}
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
	mut think_budget := 0
	if tb_any := req_map['thinking_budget_tokens'] {
		if !(tb_any is json2.Null) {
			think_budget = parse_strict_int_any(tb_any) or {
				return error('thinking_budget_tokens must be an integer')
			}
			if think_budget < 0 {
				return error('thinking_budget_tokens must be non-negative')
			}
		}
	}
	if th_any := req_map['thinking'] {
		if !(th_any is json2.Null) {
			thm := th_any.as_map()
			if bt := thm['budget_tokens'] {
				if !(bt is json2.Null) {
					think_budget = parse_strict_int_any(bt) or {
						return error('thinking.budget_tokens must be an integer')
					}
					if think_budget < 0 {
						return error('thinking.budget_tokens must be non-negative')
					}
				}
			}
		}
	}
	grammar_src := extract_grammar_spec(req_map)!
	prompt_lp_n := parse_prompt_logprobs_opt(req_map)
	ret_prog := parse_return_progress_opt(req_map, '')
	ret_tim := parse_timings_opt(req_map)
	has_l_omega, l_omega, has_l_ref, l_ref := parse_loopcd_overrides(req_map)!
	return RequestForwardExtras{
		logit_bias:             logit_bias
		want_logprobs:          want_logprobs
		top_logprobs:           top_logprobs
		prompt_logprobs_n:      prompt_lp_n
		min_tokens:             min_toks
		n_branches:             n_branches
		best_of:                best_of
		decode_mode:            decode_mode
		thinking_budget_tokens: think_budget
		reasoning_effort:       effort
		grammar_src:            grammar_src
		has_loopcd_omega:       has_l_omega
		loopcd_omega:           l_omega
		weight_edits:           parse_weight_edits_from_req(req_map)
		has_loopcd_ref:         has_l_ref
		loopcd_ref:             l_ref
		return_progress:        ret_prog
		return_timings:         ret_tim
	}
}

fn (mut h Handler) compute_budget_for_request(prompt_toks int, params &cognition.SamplerParams, enable_thinking bool, extras &RequestForwardExtras) scheduler.RequestContextBudget {
	cfg := h.cfg_store.snapshot()
	return scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:          prompt_toks
		max_tokens:             params.max_tokens
		min_tokens:             extras.min_tokens
		n:                      extras.n_branches
		best_of:                extras.best_of
		enable_thinking:        enable_thinking
		thinking_budget_tokens: extras.thinking_budget_tokens
		reasoning_effort:       extras.reasoning_effort
		is_decision_only:       extras.is_decision_only
		is_extraction:          extras.is_extraction
		extraction_fields:      extras.extraction_fields
		draft_tokens:           cfg.draft_tokens
		page_size:              cfg.page_size
		model_max_seq_len:      cfg.max_seq_len
	})
}

fn with_budget_headers(resp http.Response, budget scheduler.RequestContextBudget) http.Response {
	if budget.max_context_tokens <= 0 {
		return resp
	}
	mut r := resp
	header_set_custom_logged(mut r.header, 'X-ESV-Max-Context-Tokens', budget.max_context_tokens.str())
	header_set_custom_logged(mut r.header, 'X-ESV-Reserved-Pages', budget.reserved_pages.str())
	return r
}

// with_step_header attaches x-esv-step-index: the last step boundary this
// response's output came from (§3/I6 truthful incremental). It is omitted
// when the owner-loop seam is off — no loop-side boundary numbering exists
// then, and a fabricated index would be untruthful.
fn with_step_header(resp http.Response, esv_step int) http.Response {
	if esv_step < 0 {
		return resp
	}
	mut r := resp
	header_set_custom_logged(mut r.header, 'x-esv-step-index', esv_step.str())
	return r
}

fn (mut h Handler) next_req_id(prefix string) string {
	seq := stdatomic.add_i64(&h.req_seq, 1)
	return '${prefix}-${seq}'
}

// guest_header_requested reports an explicit x-es-guest client header on a live request.
fn guest_header_requested(req http.Request) bool {
	raw := header_get_custom_any(req.header, ['x-es-guest', 'X-Es-Guest']).trim_space().to_lower()
	return raw == '1' || raw == 'true' || raw == 'yes'
}

// authenticated_session_stash_key derives the pinned-system-prompt stash key from a
// verified request credential (signed session cookie, master API key, or recognized
// scoped API key) and never from arbitrary client-supplied session/run headers. An
// unauthenticated caller receives no stash key and therefore cannot grow or replace
// another session's pinned KV pages.
fn (mut h Handler) authenticated_session_stash_key(req http.Request) string {
	validate_localhost_origin_csrf(req, true) or { return '' }
	cookie := extract_session_cookie(req)
	if cookie.len > 0 && h.cookie_signer.verify_session(cookie, time.now().unix()) {
		return 'session:${substrate.sha256_hex_str(cookie)}'
	}
	presented := extract_presented_api_key(req)
	if presented.len == 0 {
		return ''
	}
	expected := h.active_api_key()
	if expected.len > 0 && constant_time_eq(presented, expected) {
		return 'apikey:${substrate.sha256_hex_str(presented)}'
	}
	if h.scoped_auth.is_configured() {
		recognized, _ := h.scoped_auth.authorize_status(presented, .inference)
		if recognized {
			return 'scoped:${substrate.sha256_hex_str(presented)}'
		}
	}
	return ''
}

// guest_mode_decision evaluates the live guest-mode trigger against active resident
// sessions in the scheduler (longest resident context) and the request's prompt size.
fn (mut h Handler) guest_mode_decision(req http.Request, prompt_tokens int, is_utility_route bool) bool {
	cfg := h.cfg_store.snapshot()
	mut resident := 0
	if h.owner != unsafe { nil } && h.sched != unsafe { nil } {
		mut sched_ref := h.sched
		mut out_ref := &resident
		h.owner.run_barrier(fn [sched_ref, mut out_ref] () {
			mut max_len := 0
			for j in sched_ref.jobs {
				if !j.finished && !j.cancelled && !j.faulted && j.seq_len > max_len {
					max_len = j.seq_len
				}
			}
			unsafe {
				*out_ref = max_len
			}
		})
	} else if h.sched != unsafe { nil } {
		h.mu.@lock()
		for j in h.sched.jobs {
			if !j.finished && !j.cancelled && !j.faulted && j.seq_len > resident {
				resident = j.seq_len
			}
		}
		h.mu.unlock()
	}
	return kv.should_run_as_guest(kv.GuestModeTriggerInput{
		prompt_tokens:             prompt_tokens
		active_resident_tokens:    resident
		max_context_tokens:        cfg.max_seq_len
		is_utility_route:          is_utility_route
		has_explicit_guest_header: guest_header_requested(req)
	})
}

// apply_request_guest_and_sys_policy stamps guest-mode and pinned-system-prompt policy
// onto live request extras before dispatch.
fn (mut h Handler) apply_request_guest_and_sys_policy(mut extras RequestForwardExtras, req http.Request, prompt_tokens int, sys_tokens int, is_utility_route bool) {
	if h.guest_mode_decision(req, prompt_tokens, is_utility_route) {
		extras.guest_request = true
	}
	key := h.authenticated_session_stash_key(req)
	if key.len > 0 && sys_tokens > 0 {
		extras.sys_stash_key = 'sys:${key}'
		extras.sys_prompt_tokens = sys_tokens
	}
}

// pin_multimodal_request_rows pins live VisionEncoderCache rows for the request so
// chunked prefill cannot evict an image entry before its visual tokens are consumed.
fn (mut h Handler) pin_multimodal_request_rows(image_spans []model.ImageEmbedSpan, req_id u64) bool {
	if req_id == 0 || image_spans.len == 0 {
		return image_spans.len == 0
	}
	if h.opts.model == unsafe { nil } || h.opts.model.vision_enc == unsafe { nil } {
		eprintln('[engine-synthesis] multimodal pin failed: model/vision cache unavailable (req=${req_id})')
		return false
	}
	mut per_image := map[u64]int{}
	for sp in image_spans {
		if sp.img_hash == 0 || sp.num_tokens <= 0 {
			continue
		}
		per_image[sp.img_hash] = (per_image[sp.img_hash] or { 0 }) + sp.num_tokens
	}
	if per_image.len == 0 {
		return true
	}
	mut venc := h.opts.model.vision_enc
	mut ec := &venc.encoder_cache
	for hash, rows in per_image {
		if !ec.pin_rows_for_image(hash, req_id, rows) {
			eprintln('[engine-synthesis] multimodal pin failed: image ${hash:x} not resident in VisionEncoderCache (req=${req_id})')
			ec.release_request(req_id)
			return false
		}
		if !ec.is_image_pinned(hash) {
			eprintln('[engine-synthesis] multimodal pin failed: image ${hash:x} pin not reflected (req=${req_id})')
			ec.release_request(req_id)
			return false
		}
	}
	return true
}

// consume_multimodal_rows_progress releases visual rows as chunked prefill advances.
fn (mut h Handler) consume_multimodal_rows_progress(image_spans []model.ImageEmbedSpan, req_id u64, processed int, mut consumed map[int]int) bool {
	if req_id == 0 || image_spans.len == 0 {
		return true
	}
	if h.opts.model == unsafe { nil } || h.opts.model.vision_enc == unsafe { nil } {
		eprintln('[engine-synthesis] multimodal consume failed: model/vision cache unavailable (req=${req_id})')
		return false
	}
	mut venc := h.opts.model.vision_enc
	mut ec := &venc.encoder_cache
	for i, sp in image_spans {
		if sp.img_hash == 0 || sp.num_tokens <= 0 {
			continue
		}
		span_end := sp.start_pos + sp.num_tokens
		target := if processed >= span_end {
			sp.num_tokens
		} else if processed > sp.start_pos {
			processed - sp.start_pos
		} else {
			0
		}
		prev := consumed[i] or { 0 }
		if target > prev {
			rem := ec.consume_rows_for_image(sp.img_hash, req_id, target - prev) or {
				eprintln('[engine-synthesis] multimodal consume failed req=${req_id} image=${sp.img_hash:x}: ${err.msg()}')
				return false
			}
			consumed[i] = target
			mut expected_rem := 0
			for j, other in image_spans {
				if other.img_hash == sp.img_hash {
					expected_rem += other.num_tokens - (consumed[j] or { 0 })
				}
			}
			if rem != expected_rem {
				eprintln('[engine-synthesis] multimodal consume mismatch req=${req_id} image=${sp.img_hash:x}: remaining=${rem} expected=${expected_rem}')
				return false
			}
		}
	}
	return true
}

// release_multimodal_request_rows drops every remaining pin held by a finished request.
fn (mut h Handler) release_multimodal_request_rows(req_id u64) {
	if h.opts.model == unsafe { nil } || h.opts.model.vision_enc == unsafe { nil } {
		return
	}
	mut venc := h.opts.model.vision_enc
	mut ec := &venc.encoder_cache
	ec.release_request(req_id)
}

// register_pinned_sys_pages stores the live prompt's leading system-prompt KV pages in
// the PageTable sys stash keyed by the caller's session stash key.
fn (mut h Handler) register_pinned_sys_pages(job_id int, prompt_ids []u32, extras &RequestForwardExtras) {
	if job_id < 0 || extras.sys_stash_key.len == 0 || extras.sys_prompt_tokens <= 0
		|| h.pt == unsafe { nil } {
		return
	}
	mut pt_ref := h.pt
	mut sched_ref := h.sched
	key := extras.sys_stash_key
	sys_toks := extras.sys_prompt_tokens
	h.run_serialized(fn [mut pt_ref, mut sched_ref, job_id, key, sys_toks, prompt_ids] () {
		pids := pt_ref.seq_pages[job_id] or { return }
		if pids.len == 0 {
			return
		}
		ps := if pt_ref.page_size > 0 { pt_ref.page_size } else { 256 }
		mut n_pages := (sys_toks + ps - 1) / ps
		if n_pages < 1 {
			n_pages = 1
		}
		if n_pages > pids.len {
			n_pages = pids.len
		}
		mut tok_n := n_pages * ps
		if tok_n > prompt_ids.len {
			tok_n = prompt_ids.len
		}
		if n_pages == 1 && tok_n > sys_toks {
			tok_n = sys_toks
		}
		if tok_n < 1 {
			return
		}
		mut gdn_slot := -1
		for j in sched_ref.jobs {
			if j.id == job_id {
				gdn_slot = j.gdn_slot
				break
			}
		}
		_ = pt_ref.stash_pinned_sys(key, pids[..n_pages], prompt_ids[..tok_n], gdn_slot) or {
			eprintln('[engine-synthesis] warning: pinned sys stash failed for key=${key}: ${err.msg()}')
			kv.PinnedSysEntry{}
		}
	})
}

// ============================================================================
// Bounded Streaming HTTP Header Reader + Localhost Origin-Header CSRF Block
// ============================================================================

pub const http_max_header_line_bytes = 16 * 1024
pub const http_max_header_block_bytes = 64 * 1024
pub const http_max_header_count = 128

// read_http_header_line_bounded reads a single CRLF/LF-terminated HTTP header
// line from r without unbounded allocation, enforcing max_line_bytes, UTF-8
// validity, and a monotonic deadline.
pub fn read_http_header_line_bounded(mut r io.Reader, max_line_bytes int, deadline_ns i64) !string {
	limit := if max_line_bytes > 0 { max_line_bytes } else { http_max_header_line_bytes }
	mut line := []u8{cap: 128}
	mut one := [1]u8{}
	for {
		if deadline_ns > 0 && time.sys_mono_now() >= deadline_ns {
			return error('header_read_timeout: request header read deadline exceeded')
		}
		n := r.read(mut one[..]) or {
			if err is io.Eof {
				if line.len == 0 {
					return error('header_read_eof: unexpected EOF before header line')
				}
				break
			}
			emsg := err.msg().to_lower()
			if emsg.contains('eof') || emsg.contains('closed') {
				if line.len == 0 {
					return error('header_read_eof: connection closed before header line')
				}
				break
			}
			return error('header_read_io: ${err.msg()}')
		}
		if n <= 0 {
			if line.len == 0 {
				return error('header_read_eof: zero bytes before header line')
			}
			break
		}
		b := one[0]
		if b == `\n` {
			break
		}
		if line.len >= limit {
			return error('header_line_too_long: header line exceeded ${limit} byte cap')
		}
		line << b
	}
	if line.len > 0 && line[line.len - 1] == `\r` {
		line.delete_last()
	}
	for b in line {
		if b == `\r` || b == 0 || (b < 0x20 && b != `\t`) || b == 0x7f {
			return error('header_invalid_ctl: disallowed control byte in HTTP header line')
		}
	}
	if !utf8.validate(line.data, line.len) {
		return error('header_invalid_utf8: non-UTF-8 bytes in HTTP header line')
	}
	return line.bytestr()
}

// read_http_header_block_bounded streams HTTP start-line and headers until the
// blank terminator line, bounding per-line bytes, total bytes, header count,
// and monotonic read deadline.
pub fn read_http_header_block_bounded(mut r io.Reader, max_line_bytes int, max_total_bytes int, max_headers int, deadline_ns i64) ![]string {
	total_cap := if max_total_bytes > 0 { max_total_bytes } else { http_max_header_block_bytes }
	count_cap := if max_headers > 0 { max_headers } else { http_max_header_count }
	mut lines := []string{cap: 16}
	mut total_bytes := 0
	for {
		line := read_http_header_line_bounded(mut r, max_line_bytes, deadline_ns)!
		total_bytes += line.len + 2
		if total_bytes > total_cap {
			return error('header_block_too_large: HTTP header block exceeded ${total_cap} byte cap')
		}
		if line.len == 0 {
			break
		}
		if lines.len > count_cap {
			return error('header_count_exceeded: HTTP header count exceeded ${count_cap}')
		}
		lines << line
	}
	return lines
}

fn is_loopback_origin_host(host string) bool {
	h := host.trim_space().trim_right('.').to_lower()
	return h == 'localhost' || h == '127.0.0.1' || h == '::1' || h == '[::1]'
}

// validate_localhost_origin_csrf blocks cross-origin browser CSRF requests
// targeting loopback-bound endpoints by inspecting Origin and Sec-Fetch-Site.
pub fn validate_localhost_origin_csrf(req http.Request, bound_is_loopback bool) ! {
	if !bound_is_loopback {
		return
	}
	origin_raw := header_get_custom_any(req.header, ['origin', 'Origin']).trim_space()
	if origin_raw.len > 0 {
		ol := origin_raw.to_lower()
		if ol == 'null' {
			return error('csrf_origin_blocked: null Origin header rejected on localhost endpoint')
		}
		scheme_end := origin_raw.index('://') or {
			return error('csrf_origin_blocked: malformed Origin header on localhost endpoint')
		}
		scheme := origin_raw[..scheme_end].to_lower()
		if scheme != 'http' && scheme != 'https' {
			return error('csrf_origin_blocked: unsupported Origin scheme on localhost endpoint')
		}
		rest := origin_raw[scheme_end + 3..]
		mut host_end := rest.len
		for i, ch in rest.bytes() {
			if ch == `/` || ch == `?` || ch == `#` {
				host_end = i
				break
			}
		}
		authority := rest[..host_end]
		if authority.contains('@') {
			return error('csrf_origin_blocked: userinfo rejected in Origin header')
		}
		mut host := ''
		if authority.starts_with('[') {
			close_idx := authority.index(']') or {
				return error('csrf_origin_blocked: malformed IPv6 Origin host')
			}
			host = authority[1..close_idx]
			after := authority[close_idx + 1..]
			if after.len > 0 {
				if !after.starts_with(':') {
					return error('csrf_origin_blocked: invalid IPv6 Origin authority suffix')
				}
				parse_strict_port(after[1..]) or {
					return error('csrf_origin_blocked: invalid IPv6 Origin port')
				}
			}
		} else if colon_idx := authority.last_index(':') {
			host = authority[..colon_idx]
			parse_strict_port(authority[colon_idx + 1..]) or {
				return error('csrf_origin_blocked: invalid Origin port')
			}
		} else {
			host = authority
		}
		if !is_loopback_origin_host(host) {
			return error('csrf_origin_blocked: non-loopback Origin rejected on localhost endpoint')
		}
	}
	sfs := header_get_custom_any(req.header, ['sec-fetch-site', 'Sec-Fetch-Site']).trim_space().to_lower()
	if sfs == 'cross-site' && req.method in [.post, .put, .delete, .patch] {
		return error('csrf_origin_blocked: cross-site Sec-Fetch-Site rejected on localhost mutating endpoint')
	}
}
