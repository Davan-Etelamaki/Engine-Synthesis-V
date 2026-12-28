module weight_reader

import multimodal
import os
import time
import x.json2

struct HttpPatchEdit {
	layer          int
	unit           int
	class_name     string
	scale_gate     f32
	mix_up_to_gate f32
	scale_down     f32
}

fn load_http_patch_edits(path string, class_filter string) ![]HttpPatchEdit {
	txt := os.read_file(path)!
	raw := json2.decode[json2.Any](txt)!
	root := raw.as_map()
	arr := (root['edits'] or { return error('missing edits in ${path}') }).as_array()
	mut out := []HttpPatchEdit{}
	for item in arr {
		em := item.as_map()
		cname := (em['class'] or { json2.Any('') }).str()
		if class_filter.len > 0 && cname != class_filter {
			continue
		}
		out << HttpPatchEdit{
			layer: (em['layer'] or { continue }).int()
			unit: (em['unit'] or { continue }).int()
			class_name: cname
			scale_gate: f32((em['scale_gate'] or { json2.Any(1.0) }).f64())
			mix_up_to_gate: f32((em['mix_up_to_gate'] or { json2.Any(0.0) }).f64())
			scale_down: f32((em['scale_down'] or { json2.Any(1.0) }).f64())
		}
	}
	return out
}

fn build_http_random_ctrl(src []HttpPatchEdit, inter_size int) []HttpPatchEdit {
	mut out := []HttpPatchEdit{cap: src.len}
	mut rng := u64(0x9e3779b97f4a7c15)
	mut used := map[string]bool{}
	for e in src {
		used['${e.layer}:${e.unit}'] = true
	}
	for e in src {
		mut cand := 0
		for {
			rng ^= rng << 13
			rng ^= rng >> 7
			rng ^= rng << 17
			cand = int(rng % u64(inter_size))
			key := '${e.layer}:${cand}'
			if key !in used {
				used[key] = true
				break
			}
		}
		out << HttpPatchEdit{
			layer: e.layer
			unit: cand
			class_name: 'RANDOM_CTRL'
			scale_gate: e.scale_gate
			mix_up_to_gate: e.mix_up_to_gate
			scale_down: e.scale_down
		}
	}
	return out
}

fn json_escape_str(s string) string {
	mut b := s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
	return '"${b}"'
}

fn encode_edits_json(edits []HttpPatchEdit) string {
	if edits.len == 0 {
		return ''
	}
	mut parts := []string{cap: edits.len}
	for e in edits {
		parts << '{"layer":${e.layer},"unit":${e.unit},"scale_gate":${e.scale_gate:.4f},"mix_up_to_gate":${e.mix_up_to_gate:.4f},"scale_down":${e.scale_down:.4f}}'
	}
	return ',"weight_edits":[${parts.join(",")}]'
}

fn http_extract_first_num(s string) string {
	mut i := 0
	for i < s.len {
		c := s[i]
		if (c >= `0` && c <= `9`) || (c == `-` && i + 1 < s.len && s[i + 1] >= `0` && s[i + 1] <= `9`) {
			start := i
			i++
			for i < s.len && ((s[i] >= `0` && s[i] <= `9`) || s[i] == `,` || s[i] == `.`) {
				i++
			}
			return s[start..i]
		}
		i++
	}
	return ''
}

fn http_norm_num(s string) string {
	mut clean := s.replace(',', '').trim_right('.')
	if clean.contains('.') {
		clean = clean.trim_right('0').trim_right('.')
	}
	return clean
}

fn http_extract_gsm8k_num(text string) string {
	if text.contains('####') {
		after := text.all_after_last('####').trim_space()
		num := http_extract_first_num(after)
		if num.len > 0 {
			return http_norm_num(num)
		}
	}
	mut last := ''
	mut i := 0
	for i < text.len {
		c := text[i]
		if (c >= `0` && c <= `9`) || (c == `-` && i + 1 < text.len && text[i + 1] >= `0` && text[i + 1] <= `9`) {
			start := i
			i++
			for i < text.len && ((text[i] >= `0` && text[i] <= `9`) || text[i] == `,` || text[i] == `.`) {
				i++
			}
			last = text[start..i]
		} else {
			i++
		}
	}
	return http_norm_num(last)
}

fn http_has_loop(text string) bool {
	words := text.split_any(' \t\n\r').filter(it.len > 0)
	if words.len < 24 {
		return false
	}
	mut counts := map[string]int{}
	for i in 0 .. words.len - 7 {
		gram := words[i..i + 8].join(' ')
		c := (counts[gram] or { 0 }) + 1
		counts[gram] = c
		if c >= 4 {
			return true
		}
	}
	return false
}

fn call_chat_completion(url string, model_name string, prompt string, max_tokens int, edits []HttpPatchEdit) !(string, int, bool, i64) {
	sw := time.new_stopwatch()
	edits_str := encode_edits_json(edits)
	body := '{"model":${json_escape_str(model_name)},"messages":[{"role":"user","content":${json_escape_str(prompt)}}],"temperature":0.0,"max_tokens":${max_tokens},"enable_thinking":false${edits_str}}'
	resp := multimodal.http_post_json_pinned_capped(url, body, multimodal.OutboundPinnedPostOptions{
		timeout:        120 * time.second
		max_resp_bytes: 4 * 1024 * 1024
		allow_loopback: true
	})!
	if resp.status_code != 200 {
		return error('HTTP ${resp.status_code}')
	}
	parsed := json2.decode[json2.Any](resp.body)!
	rm := parsed.as_map()
	choices := (rm['choices'] or { return error('missing choices') }).as_array()
	if choices.len == 0 {
		return error('empty choices')
	}
	c0 := choices[0].as_map()
	msg := (c0['message'] or { return error('missing message') }).as_map()
	content := (msg['content'] or { json2.Any('') }).str()
	finish := (c0['finish_reason'] or { json2.Any('') }).str()
	mut comp_toks := 0
	if u_any := rm['usage'] {
		um := u_any.as_map()
		comp_toks = (um['completion_tokens'] or { json2.Any(0) }).int()
	}
	return content, comp_toks, finish == 'stop', sw.elapsed().milliseconds()
}

pub fn run_http_bench_gsm8k(url string, model_name string, gsm8k_path string, patch_path string, n_items int, max_tokens int) ! {
	p_all := load_http_patch_edits(patch_path, '')!
	p_loop := load_http_patch_edits(patch_path, 'UNLOCK_THINK_LOOP_BRAKE')!
	p_gate := load_http_patch_edits(patch_path, 'UNLOCK_GATE_CHOKED')!
	p_voice := load_http_patch_edits(patch_path, 'UNLOCK_VOICE_ATTENUATED')!
	p_rand := build_http_random_ctrl(p_all, 3584)

	raw_txt := os.read_file(gsm8k_path)!
	rows := json2.decode[json2.Any](raw_txt)!.as_array()
	mut count := n_items
	if count > rows.len {
		count = rows.len
	}
	mut questions := []string{cap: count}
	mut gold := []string{cap: count}
	for i in 0 .. count {
		rm := rows[i].as_map()
		questions << (rm['question'] or { continue }).str()
		gold << http_extract_gsm8k_num((rm['answer'] or { continue }).str())
	}

	arm_names := ['BASE', 'MODEL_PATCH', 'LOOP_BRAKE_ONLY', 'GATE_CHOKED_ONLY', 'VOICE_ATTEN_ONLY', 'RANDOM_CTRL']
	arm_edits := [[HttpPatchEdit{}][1..], p_all, p_loop, p_gate, p_voice, p_rand]
	mut base_ok := []bool{len: count}
	mut base_text0 := ''

	println('HTTP_BENCH_GSM8K url=${url} model=${model_name} patch=${patch_path} n=${count} max_tokens=${max_tokens}')
	for ai, aname in arm_names {
		edits := arm_edits[ai]
		mut correct := 0
		mut loops := 0
		mut truncs := 0
		mut tot_toks := 0
		mut tot_ms := i64(0)
		mut wins := 0
		mut losses := 0
		for i in 0 .. count {
			prompt := 'Solve step by step and end with #### <number>.\n\n${questions[i]}'
			content, ctoks, hit_eos, ms := call_chat_completion(url, model_name, prompt, max_tokens, edits)!
			if ai == 0 && i == 0 {
				base_text0 = content
			}
			pred := http_extract_gsm8k_num(content)
			is_ok := pred.len > 0 && pred == gold[i]
			if is_ok {
				correct++
			}
			if ai == 0 {
				base_ok[i] = is_ok
			} else {
				if is_ok && !base_ok[i] {
					wins++
				} else if !is_ok && base_ok[i] {
					losses++
				}
			}
			if http_has_loop(content) {
				loops++
			}
			if !hit_eos {
				truncs++
			}
			tot_toks += ctoks
			tot_ms += ms
		}
		acc := f64(correct) * 100.0 / f64(count)
		mean_tok := f64(tot_toks) / f64(count)
		tps := if tot_ms > 0 { f64(tot_toks) * 1000.0 / f64(tot_ms) } else { 0.0 }
		println('ARM ${aname} edits=${edits.len} acc=${correct}/${count} (${acc:.1f}%) wins=${wins} losses=${losses} loops=${loops} truncs=${truncs} mean_tok=${mean_tok:.1f} tok_s=${tps:.1f}')
	}

	// Per-call immutability check
	p0 := 'Solve step by step and end with #### <number>.\n\n${questions[0]}'
	repro0, _, _, _ := call_chat_completion(url, model_name, p0, max_tokens, []HttpPatchEdit{})!
	immut := repro0 == base_text0
	println('IMMUTABILITY_CHECK base_immutable=${immut}')
	if !immut {
		return error('immutability check FAILED: base response changed after patched calls!')
	}
}
