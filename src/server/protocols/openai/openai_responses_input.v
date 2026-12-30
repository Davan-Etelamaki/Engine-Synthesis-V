module openai

import contracts
import crypto.hmac
import crypto.rand
import crypto.sha256
import encoding.base64
import json2
import net.http
import os
import server.infra
import server.protocols.shared
import server.security
import server.wire
import strings
import sys
import time
import tokenizer

const responses_known_fields = [
	'model',
	'input',
	'instructions',
	'stream',
	'stream_options',
	'temperature',
	'top_p',
	'max_output_tokens',
	'max_tokens',
	'min_tokens',
	'n',
	'best_of',
	'reasoning_effort',
	'reasoning',
	'thinking',
	'stop',
	'store',
	'previous_response_id',
	'tools',
	'background',
	'text',
	'enable_thinking',
	'preserve_thinking',
	'chat_template',
	'chat_template_kwargs',
	'seed',
	'top_k',
	'min_p',
	'repetition_penalty',
	'presence_penalty',
	'frequency_penalty',
	'response_format',
	'response_templates',
	'generate',
	'stream_id',
	'type',
	'tool_choice',
	'metadata',
	'truncation',
	'parallel_tool_calls',
	'include',
	'user',
	'prompt_cache_key',
	'prompt_cache_options',
	'service_tier',
	'max_tool_calls',
	'safety_identifier',
	'logprobs',
	'top_logprobs',
	'logit_bias',
	'decode_mode',
	'context_management',
	'loopcd_omega',
	'loopcd_ref',
	'return_progress',
	'timings_per_token',
]

pub fn effective_compaction_secret(mut st security.PersistentCompactionKey, ephemeral []u8, force_ephemeral bool, home_dir string) []u8 {
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if force_ephemeral {
		return ephemeral
	}
	if st.loaded && st.key.len == 32 {
		return st.key.clone()
	}
	home := if home_dir.len > 0 { home_dir } else { os.home_dir() }
	if home.len > 0 {
		dir := os.join_path(home, '.cache', 'engine-synthesis')
		key_path := os.join_path(dir, 'compaction_secret.key')
		rfd := sys.open(key_path, sys.o_rdonly | sys.o_nofollow | sys.o_cloexec)
		if rfd >= 0 {
			mut key_buf := []u8{len: 33}
			mut total := 0
			mut read_ok := true
			mut read_errno := 0
			for total < key_buf.len {
				n := sys.read(rfd, unsafe { voidptr(&key_buf[total]) }, u64(key_buf.len - total))
				if n < 0 {
					err_no := sys.last_errno()
					if err_no == sys.eintr {
						continue
					}
					read_errno = err_no
					read_ok = false
					break
				}
				if n == 0 {
					break
				}
				total += int(n)
			}
			close_ok := sys.close(rfd) == 0
			if !close_ok {
				eprintln('[engine-synthesis] warning: failed to close compaction secret file errno=${sys.last_errno()}')
			}
			if !read_ok {
				eprintln('[engine-synthesis] warning: failed to read compaction secret file errno=${read_errno}')
			} else if close_ok && total != 32 {
				eprintln('[engine-synthesis] warning: unexpected compaction secret file length ${total} (expected 32)')
			}
			if read_ok && close_ok && total == 32 {
				st.key = key_buf[..32].clone()
				st.loaded = true
				return st.key.clone()
			}
		} else {
			open_errno := sys.last_errno()
			if open_errno != sys.enoent {
				eprintln('[engine-synthesis] warning: safe open failed for compaction secret file errno=${open_errno}')
			}
		}
		if ephemeral.len == 32 {
			os.mkdir_all(dir) or {
				eprintln('[engine-synthesis] warning: failed to create secret dir ${dir}: ${err}')
				st.key = ephemeral.clone()
				st.loaded = true
				return st.key.clone()
			}
			tmp_path := '${key_path}.tmp.${os.getpid()}.${time.now().unix_nano()}'
			flags := sys.o_wronly | sys.o_creat | sys.o_excl | sys.o_nofollow | sys.o_cloexec
			fd := sys.open_mode(tmp_path, flags, u32(0o600))
			if fd < 0 {
				eprintln('[engine-synthesis] warning: failed to create temp secret file errno=${sys.last_errno()}')
				st.key = ephemeral.clone()
				st.loaded = true
				return st.key.clone()
			}
			mut written := 0
			mut write_ok := true
			for written < ephemeral.len {
				n := sys.write(fd, unsafe { voidptr(&ephemeral[written]) }, u64(ephemeral.len - written))
				if n < 0 {
					if sys.last_errno() == sys.eintr {
						continue
					}
					write_ok = false
					break
				}
				if n == 0 {
					write_ok = false
					break
				}
				written += int(n)
			}
			if write_ok && sys.fsync(fd) != 0 {
				eprintln('[engine-synthesis] warning: failed to fsync temp secret file errno=${sys.last_errno()}')
				write_ok = false
			}
			if sys.close(fd) != 0 {
				eprintln('[engine-synthesis] warning: failed to close temp secret file errno=${sys.last_errno()}')
				write_ok = false
			}
			if !write_ok || written != ephemeral.len {
				os.rm(tmp_path) or {
					eprintln('[engine-synthesis] warning: failed to remove failed temp secret file: ${err}')
				}
				eprintln('[engine-synthesis] warning: failed to persist compaction secret cleanly')
				st.key = ephemeral.clone()
				st.loaded = true
				return st.key.clone()
			}
			os.mv(tmp_path, key_path) or {
				os.rm(tmp_path) or {
					eprintln('[engine-synthesis] warning: failed to remove temp secret file after mv failure: ${err}')
				}
				eprintln('[engine-synthesis] warning: failed to atomically install compaction secret: ${err}')
				st.key = ephemeral.clone()
				st.loaded = true
				return st.key.clone()
			}
			dir_fd := sys.open(dir, sys.o_rdonly | sys.o_directory | sys.o_nofollow | sys.o_cloexec)
			if dir_fd >= 0 {
				if sys.fsync(dir_fd) != 0 {
					eprintln('[engine-synthesis] warning: failed to fsync secret dir errno=${sys.last_errno()}')
				}
				if sys.close(dir_fd) != 0 {
					eprintln('[engine-synthesis] warning: failed to close secret dir errno=${sys.last_errno()}')
				}
			} else {
				eprintln('[engine-synthesis] warning: failed to open secret dir for fsync errno=${sys.last_errno()}')
			}
			st.key = ephemeral.clone()
			st.loaded = true
			return st.key.clone()
		}
	}
	return ephemeral
}

pub fn sign_compaction_summary(secret []u8, summary string) string {
	return infra.sign_compaction_summary(secret, summary)
}

pub fn verify_compaction_summary(secret []u8, encrypted_content string) (string, bool) {
	enc := encrypted_content.trim_space()
	if enc.len == 0 || secret.len < 32 {
		return '', false
	}
	if enc.starts_with('v1.') {
		rest := enc[3..]
		dot_idx := rest.index('.') or { return '', false }
		if dot_idx == 64 && dot_idx + 1 < rest.len {
			sig_hex := rest[..64]
			b64 := rest[65..]
			decoded := base64.decode_str(b64)
			expected := hmac.new(secret, decoded.bytes(), sha256.sum, sha256.block_size).hex()
			if security.constant_time_eq(sig_hex, expected) {
				return decoded, true
			}
			// Fail closed: never return unauthenticated payload bytes on HMAC mismatch.
			return '', false
		}
	}
	return '', false
}

pub fn next_hex_id(mut ctx OpenAiProtocolState, prefix string) !string {
	raw := rand.bytes(12) or {
		return error('CSPRNG failure generating ID for ${prefix}: ${err}')
	}
	return '${prefix}_${raw.hex()}'
}

pub fn parse_responses_tools(m map[string]json2.Any) !([]tokenizer.ChatTool, string, map[string]bool) {
	mut custom_names := map[string]bool{}
	ta := m['tools'] or { return []tokenizer.ChatTool{}, '', custom_names }
	arr := match ta {
		[]json2.Any { ta }
		json2.Null { return []tokenizer.ChatTool{}, '', custom_names }
		else { return error('tools|invalid_input|`tools` must be an array.') }
	}
	if arr.len == 0 {
		return []tokenizer.ChatTool{}, '', custom_names
	}
	hosted_types := ['web_search', 'web_search_preview', 'web_search_preview_2025_03_11', 'file_search',
		'code_interpreter', 'computer_use_preview', 'image_generation', 'mcp']
	mut out := []tokenizer.ChatTool{cap: arr.len}
	mut norm_json := []string{cap: arr.len}
	for item in arr {
		tm := match item {
			map[string]json2.Any { item }
			else { return error('tools|invalid_input|Every item in `tools` must be an object.') }
		}
		ttype := (tm['type'] or { json2.Any('function') }).str().trim_space().to_lower()
		if hosted_types.contains(ttype) {
			continue
		}
		if ttype == 'namespace' {
			ns_name := (tm['name'] or { json2.Any('') }).str().trim_space()
			ns_desc := (tm['description'] or { json2.Any('') }).str()
			if sub_any := tm['tools'] {
				if sub_any !is []json2.Any {
					return error('tools|invalid_input|`tools` inside a `namespace` tool must be an array.')
				}
				for sub in sub_any.as_array() {
					sm := match sub {
						map[string]json2.Any { sub }
						else { continue }
					}
					sub_type := (sm['type'] or { json2.Any('function') }).str().trim_space().to_lower()
					if hosted_types.contains(sub_type) {
						continue
					}
					mut cname := ''
					mut cdesc := ''
					mut cparams := '{}'
					if fn_any := sm['function'] {
						if fn_any !is map[string]json2.Any {
							return error('tools|invalid_input|`function` inside a tool must be an object.')
						}
						fn_map := fn_any.as_map()
						cname = (fn_map['name'] or { json2.Any('') }).str().trim_space()
						cdesc = (fn_map['description'] or { json2.Any('') }).str()
						if p := fn_map['parameters'] {
							cparams = p.json_str()
						}
					} else {
						cname = (sm['name'] or { json2.Any('') }).str().trim_space()
						cdesc = (sm['description'] or { json2.Any('') }).str()
						if p := sm['parameters'] {
							cparams = p.json_str()
						}
					}
					if cname.len == 0 {
						continue
					}
					flat_name := if ns_name.len > 0 { '${ns_name}__${cname}' } else { cname }
					full_desc := if ns_desc.len > 0 && cdesc.len > 0 {
						'[${ns_name}] ${cdesc}'
					} else if cdesc.len > 0 {
						cdesc
					} else {
						ns_desc
					}
					if sub_type == 'custom' {
						custom_names[flat_name] = true
						cparams = '{"type":"object","properties":{"input":{"type":"string","description":"Freeform tool input"}},"required":["input"]}'
					}
					out << tokenizer.ChatTool{
						tool_type: 'function'
						function:  tokenizer.ChatToolFunction{
							name:        flat_name
							description: full_desc
							parameters:  cparams
						}
					}
					norm_json << '{"type":"function","function":{"name":${wire.jstr(flat_name)},"description":${wire.jstr(full_desc)},"parameters":${cparams}}}'
				}
			}
			continue
		}
		if ttype == 'custom' {
			cname := security.sanitize_control_text_boundary((tm['name'] or { json2.Any('') }).str()).sanitized.trim_space()
			if cname.len == 0 {
				return error('tools|invalid_input|`custom` tool requires a non-empty `name`.')
			}
			mut cdesc := (tm['description'] or { json2.Any('') }).str()
			if fmt_any := tm['format'] {
				if fmt_any is map[string]json2.Any {
					ftype := (fmt_any['type'] or { json2.Any('text') }).str()
					syntax := (fmt_any['syntax'] or { json2.Any('') }).str()
					if ftype == 'grammar' && syntax.len > 0 {
						cdesc = if cdesc.len > 0 {
							'${cdesc} (format: ${syntax})'
						} else {
							'Freeform custom tool (format: ${syntax})'
						}
					}
				}
			}
			custom_names[cname] = true
			cparams := '{"type":"object","properties":{"input":{"type":"string","description":"Freeform tool input"}},"required":["input"]}'
			out << tokenizer.ChatTool{
				tool_type: 'function'
				function:  tokenizer.ChatToolFunction{
					name:        cname
					description: cdesc
					parameters:  cparams
				}
			}
			norm_json << '{"type":"function","function":{"name":${wire.jstr(cname)},"description":${wire.jstr(cdesc)},"parameters":${cparams}}}'
			continue
		}
		if ttype != 'function' {
			continue
		}
		mut name := ''
		mut desc := ''
		mut params_str := '{}'
		if fn_any := tm['function'] {
			if fn_any !is map[string]json2.Any {
				return error('tools|invalid_input|`function` inside a tool must be an object.')
			}
			fn_map := fn_any.as_map()
			name = (fn_map['name'] or { json2.Any('') }).str()
			desc = (fn_map['description'] or { json2.Any('') }).str()
			if p := fn_map['parameters'] {
				params_str = p.json_str()
			}
		} else {
			name = (tm['name'] or { json2.Any('') }).str()
			desc = (tm['description'] or { json2.Any('') }).str()
			if p := tm['parameters'] {
				params_str = p.json_str()
			}
		}
		name = security.sanitize_control_text_boundary(name).sanitized.trim_space()
		if name.len == 0 {
			continue
		}
		out << tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:        name
				description: desc
				parameters:  params_str
			}
		}
		norm_json << '{"type":"function","function":{"name":${wire.jstr(name)},"description":${wire.jstr(desc)},"parameters":${params_str}}}'
	}
	tools_json := if norm_json.len > 0 { '[${norm_json.join(',')}]' } else { '' }
	return out, tools_json, custom_names
}

pub fn parse_responses_text_format(hooks contracts.CognitionProtocolHooks, m map[string]json2.Any) !(string, string, string) {
	tx := m['text'] or { return '', '', '' }
	tm := match tx {
		map[string]json2.Any { tx }
		json2.Null { return '', '', '' }
		else { return error('text|invalid_input|`text` must be an object.') }
	}
	fv := tm['format'] or { return '', '', '' }
	fm := match fv {
		map[string]json2.Any { fv }
		json2.Null { return '', '', '' }
		else { return error('text.format|invalid_input|`text.format` must be an object.') }
	}
	ftype_any := fm['type'] or { json2.Any('auto') }
	ftype := match ftype_any {
		string { ftype_any }
		else { 'auto' }
	}
	match ftype {
		'auto', 'text' { return '', '', '' }
		'json_object' {
			gsrc, verr_opt := validate_and_compile_response_format_grammar(hooks, 'json_object', fm)
			if verr := verr_opt {
				return error('text.format|invalid_input|${verr.body}')
			}
			return 'Respond with a valid JSON object only.', fv.json_str(), gsrc
		}
		'json_schema' {
			gsrc, verr_opt := validate_and_compile_response_format_grammar(hooks, 'json_schema', fm)
			if verr := verr_opt { return error('text.format.schema|invalid_input|${verr.body}') }
			schema_str := if s := fm['schema'] {
				s.json_str()
			} else if js := fm['json_schema'] {
				js.json_str()
			} else {
				'{}'
			}
			return 'Respond with valid JSON conforming to this schema: ${schema_str}', fv.json_str(), gsrc
		}
		else {
			return error('text.format.type|unsupported_feature|`text.format.type` `${ftype}` is not supported.')
		}
	}
}

fn append_or_merge_chat_message(mut msgs []tokenizer.ChatMessage, msg tokenizer.ChatMessage) {
	if msg.role == 'assistant' && msgs.len > 0 && msgs[msgs.len - 1].role == 'assistant' {
		prev := msgs[msgs.len - 1]
		new_rc := if msg.reasoning_content.len > 0 {
			if prev.reasoning_content.len > 0 {
				prev.reasoning_content + '\n' + msg.reasoning_content
			} else {
				msg.reasoning_content
			}
		} else {
			prev.reasoning_content
		}
		mut new_tcs := prev.tool_calls.clone()
		if msg.tool_calls.len > 0 {
			new_tcs << msg.tool_calls
		}
		new_content := if msg.content.len > 0 {
			if prev.content.len > 0 {
				prev.content + '\n' + msg.content
			} else {
				msg.content
			}
		} else {
			prev.content
		}
		msgs[msgs.len - 1] = tokenizer.ChatMessage{
			...prev
			content:           new_content
			reasoning_content: new_rc
			tool_calls:        new_tcs
		}
		return
	}
	msgs << msg
}

pub fn parse_responses_input_items_with_media(m map[string]json2.Any, allow_empty bool, compaction_secret []u8, media_offset int) !([]tokenizer.ChatMessage, []infra.MediaAttachment) {
	mut msgs := []tokenizer.ChatMessage{}
	mut media := []infra.MediaAttachment{}
	roles_ok := ['system', 'developer', 'user', 'assistant']
	inp := m['input'] or {
		if allow_empty {
			return msgs, media
		}
		return error('input|missing_required_parameter|Missing required parameter: `input`.')
	}
	match inp {
		string {
			if inp.len == 0 {
				if allow_empty {
					return msgs, media
				}
				return error('input|invalid_input|`input` must be a non-empty string or a non-empty array of message items.')
			}
			msgs << tokenizer.ChatMessage{
				role:    'user'
				content: inp
			}
		}
		[]json2.Any {
			if inp.len == 0 {
				if allow_empty {
					return msgs, media
				}
				return error('input|invalid_input|`input` must be a non-empty string or a non-empty array of message items.')
			}
			for item in inp {
				im := match item {
					map[string]json2.Any { item }
					else {
						return error('input|invalid_input|Every `input` item must be an object.')
					}
				}
				itype := (im['type'] or { json2.Any('') }).str()
				if itype == 'function_call' {
					call_id := (im['call_id'] or { im['id'] or { json2.Any('') } }).str()
					fn_name := (im['name'] or { json2.Any('') }).str()
					args_val := im['arguments'] or { json2.Any('{}') }
					args_str := match args_val {
						string { args_val }
						else { args_val.json_str() }
					}
					append_or_merge_chat_message(mut msgs, tokenizer.ChatMessage{
						role:       'assistant'
						content:    ''
						tool_calls: [
							tokenizer.ChatToolCall{
								id:        call_id
								call_type: 'function'
								name:      fn_name
								arguments: args_str
							},
						]
					})
					continue
				}
				if itype == 'function_call_output' {
					call_id := (im['call_id'] or { json2.Any('') }).str()
					out_val := im['output'] or { json2.Any('') }
					out_str := match out_val {
						string {
							out_val
						}
						[]json2.Any {
							mut osb := strings.new_builder(128)
							for op in out_val {
								match op {
									string {
										osb.write_string(op)
									}
									map[string]json2.Any {
										ot := (op['type'] or { json2.Any('') }).str()
										if ot in ['input_text', 'output_text', 'text'] {
											osb.write_string((op['text'] or { json2.Any('') }).str())
										} else if att := infra.extract_media_attachment(op) {
											midx := media_offset + media.len
											media << att
											osb.write_string('<|esv_media_${midx}|>')
										} else {
											osb.write_string(op.json_str())
										}
									}
									else {
										osb.write_string(op.str())
									}
								}
							}
							osb.str()
						}
						else {
							out_val.json_str()
						}
					}
					msgs << tokenizer.ChatMessage{
						role:         'tool'
						content:      out_str
						tool_call_id: call_id
					}
					continue
				}
				if itype == 'compaction' {
					mut decoded := ''
					mut verified := false
					if enc_any := im['encrypted_content'] {
						enc_s := enc_any.str().trim_space()
						if enc_s.len > 0 {
							decoded, verified = verify_compaction_summary(compaction_secret, enc_s)
						}
					}
					if decoded.len == 0 {
						if sum_any := im['summary'] {
							decoded = sum_any.str()
							verified = false
						}
					}
					// Only server-signed compaction summaries may enter role: 'system';
					// unverified/client-supplied compaction text is downgraded to 'assistant'.
					append_or_merge_chat_message(mut msgs, tokenizer.ChatMessage{
						role:    if verified { 'system' } else { 'assistant' }
						content: 'Compacted conversation summary:\n${decoded}'
					})
					continue
				}
				if itype == 'custom_tool_call' {
					call_id := (im['call_id'] or { im['id'] or { json2.Any('') } }).str()
					cname := (im['name'] or { json2.Any('') }).str()
					raw_inp := (im['input'] or { json2.Any('') }).str()
					args_json := '{"input":${wire.jstr(raw_inp)}}'
					append_or_merge_chat_message(mut msgs, tokenizer.ChatMessage{
						role:       'assistant'
						content:    ''
						tool_calls: [
							tokenizer.ChatToolCall{
								id:        call_id
								call_type: 'function'
								name:      cname
								arguments: args_json
							},
						]
					})
					continue
				}
				if itype == 'custom_tool_call_output' {
					call_id := (im['call_id'] or { json2.Any('') }).str()
					out_val := im['output'] or { json2.Any('') }
					out_str := match out_val {
						string { out_val }
						else { out_val.json_str() }
					}
					msgs << tokenizer.ChatMessage{
						role:         'tool'
						content:      out_str
						tool_call_id: call_id
					}
					continue
				}
				if itype == 'reasoning' {
					mut r_txt := ''
					if enc_any := im['encrypted_content'] {
						enc_s := enc_any.str().trim_space()
						if enc_s.len > 0 {
							decoded, verified := verify_compaction_summary(compaction_secret, enc_s)
							if verified && decoded.len > 0 {
								r_txt = decoded
							}
						}
					}
					if r_txt.len == 0 {
						if c_any := im['content'] {
							if c_any is []json2.Any {
								mut rsb := strings.new_builder(64)
								for part in c_any {
									if part is map[string]json2.Any {
										rsb.write_string((part['text'] or { json2.Any('') }).str())
									}
								}
								r_txt = rsb.str()
							}
						}
					}
					if r_txt.len == 0 {
						if s_any := im['summary'] {
							match s_any {
								string {
									r_txt = s_any
								}
								[]json2.Any {
									mut ssb := strings.new_builder(64)
									for part in s_any {
										match part {
											string {
												ssb.write_string(part)
											}
											map[string]json2.Any {
												pt := (part['type'] or { json2.Any('') }).str()
												if pt == 'summary_text' || pt.len == 0 || 'text' in part {
													ssb.write_string((part['text'] or { json2.Any('') }).str())
												}
											}
											else {}
										}
									}
									r_txt = ssb.str()
								}
								else {}
							}
						}
					}
					if r_txt.len > 0 {
						append_or_merge_chat_message(mut msgs, tokenizer.ChatMessage{
							role:              'assistant'
							content:           ''
							reasoning_content: r_txt
						})
					}
					continue
				}
				if itype in ['item_reference', 'web_search_call', 'file_search_call', 'mcp_list_tools',
					'mcp_call'] {
					continue
				}
				role_any := im['role'] or {
					return error('input|invalid_input|Every `input` item must carry a string `role`.')
				}
				role := match role_any {
					string { role_any }
					else { return error('input|invalid_input|`role` must be a string.') }
				}
				if !roles_ok.contains(role) {
					return error('input|invalid_input|Unsupported role `${role}` in `input` item (allowed: system|developer|user|assistant).')
				}
				cont_any := im['content'] or {
					return error('input|invalid_input|Every `input` item must carry `content`.')
				}
				mut text := ''
				match cont_any {
					string {
						text = cont_any
					}
					[]json2.Any {
						mut text_sb := strings.new_builder(128)
						for part in cont_any {
							pm := match part {
								map[string]json2.Any { part }
								else {
									return error('input|invalid_input|`content` parts must be objects of shape {type:"input_text",text}.')
								}
							}
							ptype_any := pm['type'] or { json2.Any('') }
							ptype := match ptype_any {
								string { ptype_any }
								else { '' }
							}
							if ptype == 'input_text' || ptype == 'output_text' || ptype == 'text' {
								ptext_any := pm['text'] or { json2.Any('') }
								ptext := match ptext_any {
									string { ptext_any }
									else {
										return error('input|invalid_input|`text` inside a content part must be a string.')
									}
								}
								text_sb.write_string(ptext)
							} else if ptype == 'refusal' {
								text_sb.write_string((pm['refusal'] or { pm['text'] or { json2.Any('') } }).str())
							} else if infra.is_audio_content_part_type(ptype) {
								return error('input|unsupported_feature|Audio content part `${ptype}` is not supported.')
							} else {
								if att := infra.extract_media_attachment(pm) {
									contracts.validate_media_role(role) or {
										return error('input|invalid_input|${err.msg()}')
									}
									midx := media_offset + media.len
									media << att
									text_sb.write_string('<|esv_media_${midx}|>')
								} else if infra.is_media_content_part_type(ptype) {
									contracts.validate_media_role(role) or {
										return error('input|invalid_input|${err.msg()}')
									}
									return error('input|unsupported_feature|Unsupported content part type `${ptype}`.')
								} else {
									return error('input|unsupported_feature|Unsupported content part type `${ptype}`.')
								}
							}
						}
						text = text_sb.str()
					}
					else {
						return error('input|invalid_input|`content` must be a string or an array of text parts.')
					}
				}
				append_or_merge_chat_message(mut msgs, tokenizer.ChatMessage{
					role:    role
					content: text
				})
			}
		}
		else {
			return error('input|invalid_input|`input` must be a string or an array of message items.')
		}
	}
	if msgs.len == 0 && !allow_empty {
		return error('input|invalid_input|`input` produced no messages.')
	}
	return msgs, media
}

pub fn prepare_responses_prompt_for_req(mut ctx OpenAiProtocolState, req http.Request, m_in map[string]json2.Any, local_store ?map[string]infra.StoredResponse, allow_empty_input bool) !PreparedResponsesRequest {
	cfg := ctx.cfg_store.snapshot()
	mut m := m_in.clone()
	m = infra.unpack_extra_body(m)
	ctx.prepare_server_tools_and_guards(mut m, 'responses', '/v1/responses')
	_ = infra.validate_max_tokens_fields(m) or {
		return error('max_tokens|invalid_input|${err.msg()}')
	}
	m.delete('max_tokens')
	m.delete('max_completion_tokens')
	m.delete('messages')

	mut model_name := cfg.served_name
	if mo := m['model'] {
		match mo {
			string {
				if mo.len > 0 && mo != cfg.served_name {
					return error('model|model_not_found|Model `${mo}` not found')
				}
				if mo.len > 0 {
					model_name = mo
				}
			}
			else {
				return error('model|invalid_input|`model` must be a string.')
			}
		}
	}

	mut sys_instructions := ''
	if ins := m['instructions'] {
		match ins {
			string { sys_instructions = ins }
			json2.Null {}
			else { return error('instructions|invalid_input|`instructions` must be a string.') }
		}
	}

	mut stream := false
	if st := m['stream'] {
		match st {
			bool { stream = st }
			json2.Null {}
			else { return error('stream|invalid_input|`stream` must be a boolean.') }
		}
	}

	if bg := m['background'] {
		match bg {
			bool {
				if bg {
					return error('background|unsupported_feature|`background` mode is not supported yet.')
				}
			}
			json2.Null {}
			else {
				return error('background|invalid_input|`background` must be a boolean.')
			}
		}
	}

	mut store_flag := true
	if sto := m['store'] {
		match sto {
			bool { store_flag = sto }
			json2.Null {}
			else { return error('store|invalid_input|`store` must be a boolean.') }
		}
	}

	mut prev_id := ''
	mut parent_rec := ?infra.StoredResponse(none)
	if pid_any := m['previous_response_id'] {
		match pid_any {
			string {
				prev_id = pid_any.trim_space()
			}
			json2.Null {}
			else {
				return error('previous_response_id|invalid_input|`previous_response_id` must be a string.')
			}
		}
		if prev_id.len > 0 {
			if ls := local_store {
				if found := ls[prev_id] {
					if caller_can_access_response(mut ctx, req, found.owner_key_hash) {
						parent_rec = found
					}
				}
			}
			if parent_rec == none && ctx.resp_store != unsafe { nil } {
				if found := ctx.resp_store.get(prev_id) {
					if caller_can_access_response(mut ctx, req, found.owner_key_hash) {
						parent_rec = found
					}
				}
			}
			if parent_rec == none {
				return error('previous_response_id|previous_response_not_found|Previous response `${prev_id}` not found.')
			}
		}
	}

	mut tools, parsed_tools_json, custom_tool_names := parse_responses_tools(m)!
	tool_choice_none := is_openai_tool_choice_none(m)
	parallel_tool_calls := parse_parallel_tool_calls(m)
	fmt_sys_inst, fmt_rf_json, fmt_gbnf_src := parse_responses_text_format(ctx.cognition_ops, m)!
	_, _, _, _ := infra.parse_loopcd_overrides(m) or {
		return error('loopcd_omega|invalid_input|${err.msg()}')
	}
	mut include_encrypted_reasoning := false
	if inc_any := m['include'] {
		if inc_any is []json2.Any {
			for it in inc_any {
				if it.str().trim_space() == 'reasoning.encrypted_content' {
					include_encrypted_reasoning = true
					break
				}
			}
		}
	}
	return_progress := wire.parse_return_progress_opt(m, '')

	if tp := m['temperature'] {
		if !(tp is json2.Null) {
			tv_f32 := infra.parse_finite_f32_any(tp) or {
				return error('temperature|invalid_input|`temperature` must be a number.')
			}
			tv := f64(tv_f32)
			if tv < 0 || tv > 2 {
				return error('temperature|out_of_range|`temperature` must be between 0 and 2.')
			}
		} else {
			m.delete('temperature')
		}
	}
	if pp := m['top_p'] {
		if !(pp is json2.Null) {
			pv_f32 := infra.parse_finite_f32_any(pp) or {
				return error('top_p|invalid_input|`top_p` must be a number.')
			}
			pv := f64(pv_f32)
			if pv <= 0 || pv > 1 {
				return error('top_p|out_of_range|`top_p` must be between 0 (exclusive) and 1.')
			}
		} else {
			m.delete('top_p')
		}
	}
	if sp := m['stop'] {
		match sp {
			string {}
			json2.Null { m.delete('stop') }
			[]json2.Any {
				for it in sp {
					match it {
						string {}
						else {
							return error('stop|invalid_input|`stop` must be a string or an array of strings.')
						}
					}
				}
			}
			else {
				return error('stop|invalid_input|`stop` must be a string or an array of strings.')
			}
		}
	}

	can_omit_input := allow_empty_input && (prev_id.len > 0 || sys_instructions.len > 0)
	mut all_media := []infra.MediaAttachment{}
	mut msgs := []tokenizer.ChatMessage{}
	if parent := parent_rec {
		msgs << parent.messages
		all_media << parent.media
	}
	input_msgs, input_media := parse_responses_input_items_with_media(m, can_omit_input, ctx.effective_compaction_secret_bytes(), all_media.len)!
	all_media << input_media
	if sys_instructions.len > 0 {
		if msgs.len > 0 && msgs[0].role == 'system' {
			// Replace previous turn's system instructions instead of accumulating duplicates.
			msgs[0] = tokenizer.ChatMessage{
				role:    'system'
				content: sys_instructions
			}
		} else {
			msgs.insert(0, tokenizer.ChatMessage{
				role:    'system'
				content: sys_instructions
			})
		}
	}
	msgs << input_msgs
	apply_openai_tool_choice(m, mut tools, mut msgs) or {
		return error('tool_choice|invalid_input|${err.msg()}')
	}
	if fmt_sys_inst.len > 0 {
		mut has_fmt := false
		for em in msgs {
			if em.role == 'system' && em.content == fmt_sys_inst {
				has_fmt = true
				break
			}
		}
		if !has_fmt {
			msgs << tokenizer.ChatMessage{
				role:    'system'
				content: fmt_sys_inst
			}
		}
	}

	mut params := infra.parse_sampler_params(m)
	if mt_opt := m['max_output_tokens'] {
		if !(mt_opt is json2.Null) {
			n := infra.parse_strict_int_any(mt_opt) or {
				return error('max_output_tokens|invalid_input|`max_output_tokens` must be an integer.')
			}
			if n < 1 {
				return error('max_output_tokens|out_of_range|`max_output_tokens` must be a positive 32-bit integer.')
			}
			params.max_tokens = n
			params = contracts.normalize_sampler_params(params)
		}
	}

	infra.validate_logit_bias_field(m) or {
		return error('logit_bias|invalid_input|${err.msg()}')
	}
	logit_bias := ctx.parse_logit_bias_with_text(m)
	want_lp, top_lp := infra.parse_logprobs_opts(m) or {
		return error('logprobs|invalid_input|${err.msg()}')
	}
	mut fwd_extras := ctx.parse_request_budget_extras(m, logit_bias, want_lp, top_lp) or {
		return error('request|invalid_input|${err.msg()}')
	}
	if fwd_extras.n_branches > 1 {
		return error('n|invalid_input|/v1/responses does not support n > 1.')
	}
	if pck_any := m['prompt_cache_key'] {
		match pck_any {
			string {
				pck := pck_any.trim_space()
				if pck.len > 0 {
					owner_hash := request_owner_principal_hash(mut ctx, req)
					if owner_hash.len > 0 {
						fwd_extras.sys_stash_key = 'pck:${owner_hash}:${pck}'
					}
				}
			}
			json2.Null {}
			else {
				return error('prompt_cache_key|invalid_input|`prompt_cache_key` must be a string.')
			}
		}
	}
	mut metadata_json := '{}'
	if md_any := m['metadata'] {
		match md_any {
			map[string]json2.Any {
				metadata_json = md_any.json_str()
			}
			json2.Null {}
			else {
				return error('metadata|invalid_input|`metadata` must be a JSON object.')
			}
		}
	}
	if fwd_extras.grammar_src.len == 0 && fmt_gbnf_src.len > 0 {
		fwd_extras = with_grammar_src(&fwd_extras, fmt_gbnf_src)
	}
	enable_think, preserve_think := shared.resolve_endpoint_thinking_flags(m,
		cfg.default_enable_thinking, fwd_extras.reasoning_effort)
	custom_tpl := default_chat_template(ctx, if cv := m['chat_template'] {
		if cv is json2.Null { '' } else { cv.str() }
	} else {
		''
	})
	ext_tools_json, ext_rf_json := infra.extract_template_json_validated(m) or {
		return error('structured_outputs|invalid_input|${err.msg()}')
	}
	tools_json := if tool_choice_none {
		''
	} else if parsed_tools_json.len > 0 {
		parsed_tools_json
	} else {
		ext_tools_json
	}
	response_format_json := if fmt_rf_json.len > 0 { fmt_rf_json } else { ext_rf_json }
	if ctx.canonicalize_tools_fn == unsafe { nil }
		|| ctx.resolve_loop_decision_fn == unsafe { nil } {
		return error('request|callback_unwired|Protocol callbacks are not wired.')
	}
	canon_tools := ctx.canonicalize_tools_fn(tools)
	tpl_effort := shared.map_template_reasoning_effort(fwd_extras.reasoning_effort)
	prompt := ctx.apply_auto_truncation_if_needed(m, cfg.max_seq_len, mut msgs, canon_tools,
		enable_think, preserve_think, custom_tpl, tokenizer.render_chat_prompt_with_effort(msgs,
			canon_tools, enable_think, preserve_think, custom_tpl, tpl_effort)) or {
		return error('request|invalid_input|${err.msg()}')
	}
	loop_dec := ctx.resolve_loop_decision_fn(cfg.loop_passes, cfg.loop_passes > 1, enable_think, 0, ?bool(none))
	if fwd_extras.grammar_src.len > 0 {
		if ctx.cognition_ops.validate_gbnf_src == unsafe { nil } {
			return error('grammar|callback_unwired|cognition_ops.validate_gbnf_src callback is not wired.')
		}
		ctx.cognition_ops.validate_gbnf_src(fwd_extras.grammar_src) or {
			return error('grammar|invalid_input|Invalid GBNF grammar: ${err}')
		}
	}
	if !allow_empty_input && all_media.len > 0 {
		mm_ids, mm_spans := ctx.prepare_multimodal_tokens(prompt, all_media) or {
			return error('input|invalid_input|Multimodal input error: ${err}')
		}
		fwd_extras = with_capture_and_media(&fwd_extras, unsafe { nil }, mm_spans, mm_ids)
	} else {
		seg_ids := encode_chat_prompt_ids(mut ctx, msgs, canon_tools, enable_think, preserve_think,
			custom_tpl, tpl_effort)
		if seg_ids.len > 0 {
			fwd_extras = with_capture_and_media(&fwd_extras, unsafe { nil },
				[]contracts.ImageEmbedSpan{}, seg_ids)
		}
	}

	truncation, service_tier, _, safety_id, cache_retention := parse_responses_request_options(m)!
	return PreparedResponsesRequest{
		model_name:                  model_name
		sys_instructions:            sys_instructions
		previous_response_id:        prev_id
		owner_key_hash:              request_owner_principal_hash(mut ctx, req)
		store_flag:                  store_flag
		stream:                      stream
		msgs:                        msgs
		media:                       all_media
		tools:                       canon_tools
		custom_tool_names:           custom_tool_names
		tool_choice_none:            tool_choice_none
		parallel_tool_calls:         parallel_tool_calls
		include_encrypted_reasoning: include_encrypted_reasoning
		return_progress:             return_progress
		params:                      params
		enable_think:                enable_think
		preserve_think:              preserve_think
		custom_tpl:                  custom_tpl
		tools_json:                  tools_json
		response_format_json:        response_format_json
		prompt:                      prompt
		loop_dec:                    loop_dec
		metadata_json:               metadata_json
		truncation:                  truncation
		service_tier:                service_tier
		safety_identifier:           safety_id
		prompt_cache_retention:      cache_retention
		fwd_extras:                  fwd_extras
	}
}

fn is_safe_response_key_name(k string) bool {
	if k.len == 0 || k.len > 64 {
		return false
	}
	for b in k.bytes() {
		if !((b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `_`
			|| b == `-`) {
			return false
		}
	}
	return true
}

pub fn sanitize_unknown_response_keys(m map[string]json2.Any) []string {
	mut unknown := []string{}
	for k, _ in m {
		if k !in responses_known_fields {
			unknown << if is_safe_response_key_name(k) { k } else { '<redacted>' }
		}
	}
	unknown.sort()
	return unknown
}

pub fn parse_responses_request_options(m map[string]json2.Any) !(string, string, bool, string, string) {
	mut truncation := 'disabled'
	if tv := m['truncation'] {
		if !(tv is json2.Null) {
			s := tv.str().trim_space().to_lower()
			if s !in ['auto', 'disabled'] {
				return error('truncation|invalid_value|Invalid `truncation`: expected auto or disabled.')
			}
			truncation = s
		}
	}
	mut service_tier := 'default'
	if sv := m['service_tier'] {
		if !(sv is json2.Null) {
			s := sv.str().trim_space().to_lower()
			if s !in ['auto', 'default', 'flex', 'priority'] {
				return error('service_tier|invalid_value|Invalid `service_tier`: expected auto, default, flex, or priority.')
			}
			service_tier = s
		}
	}
	mut include_usage := false
	if sov := m['stream_options'] {
		if !(sov is json2.Null) {
			if sov is map[string]json2.Any {
				sm := sov.as_map()
				if iu := sm['include_usage'] {
					if !(iu is json2.Null) {
						if iu is bool {
							include_usage = iu
						} else {
							return error('stream_options.include_usage|invalid_value|`stream_options.include_usage` must be a boolean.')
						}
					}
				}
			} else {
				return error('stream_options|invalid_value|`stream_options` must be a JSON object.')
			}
		}
	}
	mut safety_id := ''
	if siv := m['safety_identifier'] {
		if !(siv is json2.Null) {
			s := siv.str().trim_space()
			if s.len > 256 {
				return error('safety_identifier|invalid_value|`safety_identifier` exceeds 256 character limit.')
			}
			safety_id = s
		}
	}
	mut cache_retention := ''
	if pcv := m['prompt_cache_options'] {
		if !(pcv is json2.Null) {
			if pcv is map[string]json2.Any {
				pm := pcv.as_map()
				if rv := pm['retention'] {
					if !(rv is json2.Null) {
						r := rv.str().trim_space().to_lower()
						if r !in ['', 'in_memory', '24h'] {
							return error('prompt_cache_options.retention|invalid_value|Invalid prompt cache retention: expected in_memory or 24h.')
						}
						cache_retention = r
					}
				}
			} else {
				return error('prompt_cache_options|invalid_value|`prompt_cache_options` must be a JSON object.')
			}
		}
	}
	unknown_keys := sanitize_unknown_response_keys(m)
	if unknown_keys.len > 0 {
		eprintln('[engine-synthesis] /v1/responses unknown_keys_count=${unknown_keys.len} keys=${unknown_keys.join(',')}')
	}
	return truncation, service_tier, include_usage, safety_id, cache_retention
}
