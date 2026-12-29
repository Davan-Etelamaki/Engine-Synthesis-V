// Deterministic Simulation Tester (DST) for ImageAgentSession state helpers
// using a pure SplitMix64 PRNG across 6 fixed seeds x 100 steps with zero I/O or
// non-determinism. Asserts JSON validity, vision/pinned caps, base anchoring,
// reasoning_content preservation, no orphaned thumbnails, and guard isolation.
// Targets: append_agent_user_message, trim_agent_messages_locked, build_agent_upstream_request_json_ex, check_agent_tool_guards, record_agent_mutating_call_fingerprint, should_count_diffusion_attempt, compact_client_layers_summary.
module integration

import json2
import server.image_agent
import server.image_agent.critic
import server.infra

struct DstRng {
mut:
	state u64
}

fn dst_rng_new(seed u64) DstRng {
	return DstRng{
		state: seed
	}
}

fn (mut r DstRng) next_u64() u64 {
	r.state += u64(0x9e3779b97f4a7c15)
	mut z := r.state
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

fn (mut r DstRng) next_int(limit int) int {
	if limit <= 1 {
		return 0
	}
	return int(r.next_u64() % u64(limit))
}

fn (mut r DstRng) next_bool(num int, den int) bool {
	return r.next_int(den) < num
}

fn dst_ctx(seed u64, step int, op string) string {
	return '[seed=0x${seed.hex()} step=${step} op=${op}]'
}

fn dst_reordered_args(variant int, prompt string, strength f64, steps int) string {
	return match variant % 3 {
		0 { '{"prompt":${infra.jstr(prompt)},"strength":${strength:.2f},"steps":${steps}}' }
		1 { '{"steps":${steps},"prompt":${infra.jstr(prompt)},"strength":${strength:.2f}}' }
		else { '{"strength":${strength:.2f},"steps":${steps},"prompt":${infra.jstr(prompt)}}' }
	}
}

fn dst_build_layers_json(count int) string {
	mut parts := []string{cap: count}
	for i := 0; i < count; i++ {
		vis := if i % 2 == 0 { 'true' } else { 'false' }
		kind := if i % 3 == 0 { 'image' } else { 'adjustment' }
		parts << '{"id":"L${i}","label":"Layer ${i}","kind":"${kind}","visible":${vis}}'
	}
	return '[${parts.join(',')}]'
}

fn dst_assert_invariants(seed u64, step int, op string, mut s image_agent.ImageAgentSession, base_attached bool, pinned_b64 map[string]bool, failed_calls map[string]string, succeeded_calls map[string]string, mut rng DstRng) {
	ctx := dst_ctx(seed, step, op)
	eff := match rng.next_int(3) {
		0 { 'low' }
		1 { 'medium' }
		else { 'high' }
	}
	ws := rng.next_bool(1, 2)
	wf := rng.next_bool(1, 2)
	mut irh_dst := image_agent.ImageAgentRouteState{}
	req_json := image_agent.build_agent_upstream_request_json_with_state(mut irh_dst, 'dst-model', eff, &s, ws, wf)

	dec := json2.decode[json2.Any](req_json) or {
		assert false, '${ctx} upstream request is not valid JSON: ${err}'
		return
	}
	assert dec is map[string]json2.Any, '${ctx} decoded request must be a JSON object'
	root := dec.as_map()
	msgs_any := root['messages'] or {
		assert false, '${ctx} missing messages field in upstream request'
		return
	}
	assert msgs_any is []json2.Any, '${ctx} messages field must be an array'
	emitted_msgs := msgs_any.as_array()
	assert emitted_msgs.len >= 1, '${ctx} expected at least system message'

	mut saw_base := false
	mut pinned_count := 0
	mut non_pinned_img_count := 0
	mut emitted_assistants := []map[string]json2.Any{}

	for m_any in emitted_msgs {
		assert m_any is map[string]json2.Any, '${ctx} emitted message must be an object'
		m := m_any.as_map()
		role := (m['role'] or { json2.Any('') }).str()
		if role == 'assistant' {
			emitted_assistants << m
			continue
		}
		if role != 'user' {
			continue
		}
		content_any := m['content'] or { json2.Null{} }
		if content_any is string {
			txt := content_any.str()
			assert !txt.contains('Downscaled preview thumbnail'), '${ctx} orphaned synthetic preview text in string-only user message'
		} else if content_any is []json2.Any {
			parts := content_any.as_array()
			mut has_image := false
			mut has_thumb_text := false
			for p_any in parts {
				if p_any !is map[string]json2.Any {
					continue
				}
				p := p_any.as_map()
				ptype := (p['type'] or { json2.Any('') }).str()
				if ptype == 'text' {
					if (p['text'] or { json2.Any('') }).str().contains('Downscaled preview thumbnail') {
						has_thumb_text = true
					}
				} else if ptype == 'image_url' {
					has_image = true
					iu := (p['image_url'] or { json2.Any(map[string]json2.Any{}) }).as_map()
					url := (iu['url'] or { json2.Any('') }).str()
					prefix := 'data:image/png;base64,'
					assert url.starts_with(prefix), '${ctx} unexpected image_url prefix'
					b64 := url[prefix.len..]
					if s.base_thumb_b64.len > 0 && b64 == s.base_thumb_b64 {
						saw_base = true
					}
					if pinned_b64[b64] {
						pinned_count++
					} else {
						non_pinned_img_count++
					}
				}
			}
			assert !(has_thumb_text && !has_image), '${ctx} orphaned synthetic preview text in image-less multipart user message'
		}
	}

	if base_attached && s.base_thumb_b64.len > 0 {
		assert saw_base, '${ctx} base_thumb_b64 ${s.base_thumb_b64} was not anchored in emitted messages'
	}
	assert pinned_count <= image_agent.image_agent_max_ref_attachments, '${ctx} pinned ref count ${pinned_count} exceeded cap ${image_agent.image_agent_max_ref_attachments}'
	assert non_pinned_img_count <= critic.image_agent_max_kept_vision_frames, '${ctx} non-pinned vision frame count ${non_pinned_img_count} exceeded cap ${critic.image_agent_max_kept_vision_frames}'

	mut src_assistants := []image_agent.ImageAgentMessage{}
	for sm in s.messages {
		if sm.role == 'assistant' {
			src_assistants << sm
		}
	}
	assert emitted_assistants.len == src_assistants.len, '${ctx} assistant count mismatch: emitted=${emitted_assistants.len} src=${src_assistants.len}'
	for i, sa in src_assistants {
		if sa.reasoning.len > 0 {
			em := emitted_assistants[i]
			rc_any := em['reasoning_content'] or {
				assert false, '${ctx} assistant[${i}] lost reasoning_content'
				return
			}
			assert rc_any.str() == sa.reasoning, '${ctx} assistant[${i}] reasoning_content mismatch'
		}
	}

	mask_hash := image_agent.agent_active_mask_hash_locked(&s)
	for _, raw in failed_calls {
		sep := raw.index('|') or { continue }
		tname := raw[..sep]
		targs := raw[sep + 1..]
		fp := image_agent.agent_tool_call_fingerprint_with_state(tname, targs, s.canvas_epoch, mask_hash)
		assert !s.seen_mutating_calls[fp], '${ctx} failed ${tname} poisoned seen_mutating_calls'
		if blocked := image_agent.check_agent_tool_guards(mut s, tname, targs, 0) {
			assert blocked.error_code != 'duplicate_tool_call', '${ctx} failed ${tname} blocked retry as duplicate_tool_call'
		}
	}
	for _, raw in succeeded_calls {
		sep := raw.index('|') or { continue }
		tname := raw[..sep]
		targs := raw[sep + 1..]
		fp := image_agent.agent_tool_call_fingerprint_with_state(tname, targs, s.canvas_epoch, mask_hash)
		assert s.seen_mutating_calls[fp], '${ctx} succeeded ${tname} missing from seen_mutating_calls'
		blocked := image_agent.check_agent_tool_guards(mut s, tname, targs, 0) or {
			assert false, '${ctx} duplicate succeeded ${tname} was not blocked'
			return
		}
		assert blocked.error_code == 'duplicate_tool_call', '${ctx} expected duplicate_tool_call for ${tname}, got ${blocked.error_code}'
	}
}

fn test_image_agent_dst_simulation() {
	seeds := [
		u64(0x1337cafebabe0001),
		u64(0x2468ace013579bdf),
		u64(0xdeadbeeffeedface),
		u64(0x0123456789abcdef),
		u64(0x9e3779b97f4a7c15),
		u64(0xf0e1d2c3b4a59687),
	]
	steps_per_seed := 100
	mutating_tools := ['run_diffusion_edit', 'run_layer_ops', 'run_upscale_detail']
	soft_non_attempts := ['grounding_required', 'missing_prompt', 'model_not_loaded',
		'invalid_dimensions', 'invalid_loras', 'duplicate_tool_call', 'parallel_diffusion_rejected']

	for seed in seeds {
		mut rng := dst_rng_new(seed)
		mut s := image_agent.ImageAgentSession{
			session_id:     'dst_${seed.hex()}'
			active_model:   'dst-sdxl'
			base_width:     1024
			base_height:    1024
			base_thumb_b64: 'BASE_THUMB_${seed.hex()}'
		}
		mut pinned_b64 := map[string]bool{}
		mut failed_calls := map[string]string{}
		mut succeeded_calls := map[string]string{}
		mut base_attached := false
		mut turn_diffusion_calls := 0
		mut call_seq := 0
		mut img_seq := 0
		mut pin_seq := 0

		// Anchor base thumbnail on turn 0 to mirror real session initialization.
		image_agent.append_agent_user_message(mut s.messages, 'Initial edit request', [
			image_agent.ImageAgentAttachment{
				b64:    s.base_thumb_b64
				label:  'Current canvas (base):'
				pinned: false
			},
		])
		base_attached = true

		for step := 0; step < steps_per_seed; step++ {
			choice := rng.next_int(10)
			mut op := ''
			match choice {
				0 {
					op = 'user_text'
					image_agent.append_agent_user_message(mut s.messages, 'User follow-up step ${step}',
						[]image_agent.ImageAgentAttachment{})
					turn_diffusion_calls = 0
				}
				1 {
					op = 'user_pinned_refs'
					batch := if pin_seq < image_agent.image_agent_max_ref_attachments + 4 {
						1 + rng.next_int(3)
					} else {
						1
					}
					mut atts := []image_agent.ImageAgentAttachment{cap: batch}
					for _ in 0 .. batch {
						pin_id := 'PIN_${seed.hex()}_${pin_seq}'
						pin_seq++
						pinned_b64[pin_id] = true
						atts << image_agent.ImageAgentAttachment{
							b64:    pin_id
							label:  'Reference image ${pin_seq}'
							pinned: true
						}
					}
					image_agent.append_agent_user_message(mut s.messages, 'Use these references (${step})',
						atts)
					turn_diffusion_calls = 0
				}
				2 {
					op = 'assistant_reasoning_and_tool'
					call_seq++
					cid := 'call_${call_seq}'
					tname := mutating_tools[rng.next_int(mutating_tools.len)]
					targs := dst_reordered_args(rng.next_int(3), 'edit ${call_seq}', 0.25 + f64(rng.next_int(6)) * 0.1,
						12 + rng.next_int(16))
					rc := if rng.next_bool(4, 5) {
						'Planning step ${step} for ${tname}'
					} else {
						''
					}
					s.messages << image_agent.ImageAgentMessage{
						role:       'assistant'
						content:    if rng.next_bool(1, 2) { 'Calling ${tname}' } else { '' }
						reasoning:  rc
						tool_calls: [
							image_agent.ImageAgentToolCall{
								id:        cid
								name:      tname
								arguments: targs
							},
						]
					}
					s.messages << image_agent.ImageAgentMessage{
						role:         'tool'
						tool_call_id: cid
						content:      '{"ok":true,"step":${step}}'
					}
				}
				3 {
					op = 'assistant_reasoning_only'
					s.messages << image_agent.ImageAgentMessage{
						role:      'assistant'
						content:   ''
						reasoning: 'Reasoning-only analysis at step ${step}'
					}
				}
				4 {
					op = 'synthetic_preview'
					img_seq++
					thumb_id := 'PREV_${seed.hex()}_${img_seq}'
					s.messages << image_agent.ImageAgentMessage{
						role:    'user'
						content: 'Visual preview of S${img_seq}:'
						images:  [
							image_agent.ImageAgentAttachment{
								b64:   thumb_id
								label: 'Downscaled preview thumbnail (<=512px) of tool output (S${img_seq}):'
							},
						]
					}
				}
				5 {
					op = 'tool_soft_fail'
					ctx := dst_ctx(seed, step, op)
					tname := mutating_tools[rng.next_int(mutating_tools.len)]
					prompt := 'soft_fail_${step}'
					args_a := dst_reordered_args(0, prompt, 0.5, 20)
					args_b := dst_reordered_args(1, prompt, 0.5, 20)
					if blocked := image_agent.check_agent_tool_guards(mut s, tname, args_a, 0) {
						assert false, '${ctx} fresh call unexpectedly blocked: ${blocked.error_code}'
					}
					err_code := if tname == 'run_diffusion_edit' {
						soft_non_attempts[rng.next_int(soft_non_attempts.len)]
					} else {
						'ops_exec_failed'
					}
					outcome := image_agent.ImageAgentToolOutcome{
						ok:         false
						error_code: err_code
					}
					if tname == 'run_diffusion_edit' {
						assert !image_agent.should_count_diffusion_attempt(tname, &outcome), '${ctx} non-attempt ${err_code} must not count'
					} else {
						assert !image_agent.should_count_diffusion_attempt(tname, &outcome), '${ctx} non-diffusion tool must not count'
					}
					fp := image_agent.agent_tool_call_fingerprint(tname, args_a)
					assert fp == image_agent.agent_tool_call_fingerprint(tname, args_b), '${ctx} canonical fingerprint mismatch across key order'
					failed_calls[fp] = '${tname}|${args_b}'
				}
				6 {
					op = 'tool_succeed_and_dedup'
					ctx := dst_ctx(seed, step, op)
					tname := mutating_tools[rng.next_int(mutating_tools.len)]
					prompt := 'succeed_${step}'
					args_a := dst_reordered_args(0, prompt, 0.6, 24)
					args_b := dst_reordered_args(2, prompt, 0.6, 24)
					assert image_agent.check_agent_tool_guards(mut s, tname, args_a, 0) == none, '${ctx} fresh call must pass guards'
					outcome := image_agent.ImageAgentToolOutcome{
						ok: true
					}
					if tname == 'run_diffusion_edit' {
						assert image_agent.should_count_diffusion_attempt(tname, &outcome), '${ctx} succeeded diffusion must count'
						turn_diffusion_calls++
					} else {
						assert !image_agent.should_count_diffusion_attempt(tname, &outcome), '${ctx} succeeded ${tname} must not count as diffusion'
					}
					image_agent.record_agent_mutating_call_fingerprint(mut s, tname, args_a)
					fp := image_agent.agent_tool_call_fingerprint(tname, args_b)
					succeeded_calls[fp] = '${tname}|${args_b}'
					blocked := image_agent.check_agent_tool_guards(mut s, tname, args_b, 0) or {
						assert false, '${ctx} reordered duplicate ${tname} must be rejected'
						return
					}
					assert blocked.error_code == 'duplicate_tool_call', '${ctx} wrong guard code: ${blocked.error_code}'
				}
				7 {
					op = 'parallel_diffusion_guard'
					ctx := dst_ctx(seed, step, op)
					args := dst_reordered_args(rng.next_int(3), 'parallel_${step}', 0.4,
						16)
					blocked := image_agent.check_agent_tool_guards(mut s, 'run_diffusion_edit', args,
						1) or {
						assert false, '${ctx} parallel run_diffusion_edit must be rejected'
						return
					}
					assert blocked.error_code == 'parallel_diffusion_rejected', '${ctx} expected parallel_diffusion_rejected, got ${blocked.error_code}'
					assert !image_agent.should_count_diffusion_attempt('run_diffusion_edit', &blocked), '${ctx} parallel rejection must not count as diffusion attempt'
				}
				8 {
					op = 'compact_layers_summary'
					ctx := dst_ctx(seed, step, op)
					mode := rng.next_int(4)
					match mode {
						0 {
							assert critic.compact_client_layers_summary('[]') == '', '${ctx} empty array should compact to empty'
						}
						1 {
							assert critic.compact_client_layers_summary('{bad-json') == '', '${ctx} malformed JSON should compact to empty'
						}
						2 {
							n := 1 + rng.next_int(23)
							raw := dst_build_layers_json(n)
							sum := critic.compact_client_layers_summary(raw)
							assert sum.len > 0 && !sum.contains(' more'), '${ctx} unexpected summary for n=${n}: ${sum}'
							s.client_layers_json = raw
							s.client_layers_sum = '${n} layers'
						}
						else {
							n := 25 + rng.next_int(10)
							raw := dst_build_layers_json(n)
							sum := critic.compact_client_layers_summary(raw)
							assert sum.contains('+${n - 24} more'), '${ctx} expected overflow suffix for n=${n}: ${sum}'
							s.client_layers_json = raw
							s.client_layers_sum = '${n} layers'
						}
					}
				}
				else {
					op = 'force_trim'
					image_agent.trim_agent_messages_locked(mut s)
					ctx := dst_ctx(seed, step, op)
					assert s.messages.len <= image_agent.image_agent_max_messages, '${ctx} trim exceeded max messages: ${s.messages.len}'
				}
			}

			if s.messages.len > image_agent.image_agent_max_messages {
				image_agent.trim_agent_messages_locked(mut s)
				assert s.messages.len <= image_agent.image_agent_max_messages, '${dst_ctx(seed, step, op)} post-op trim exceeded max messages'
			}
			dst_assert_invariants(seed, step, op, mut s, base_attached, pinned_b64, failed_calls,
				succeeded_calls, mut rng)
		}
	}
}
