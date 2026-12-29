module prompt_assist
import server.infra
import server.wire

import diffusion.core
import diffusion.preproc
import json2
import math
import strings

const prompt_assist_max_loras = 64
const prompt_assist_max_suggested_cns = 2
const prompt_assist_max_suggested_loras = 4
const prompt_assist_max_chat_items = 32
pub const prompt_assist_max_chat_entry_len = 1024
pub const prompt_assist_max_chat_total_len = 6144
const prompt_assist_max_ref_images = 4
const prompt_assist_max_active_cns = 8

pub struct PromptAssistModelContext {
pub:
	model_name             string
	arch                   string
	is_distilled           bool
	width                  int
	height                 int
	steps                  int
	cfg_scale              f32
	sampler                string
	scheduler              string
	valid_schedulers       []string
	supports_clip_skip     bool
	has_mask               bool
	auto_mask_active       bool
	compatible_controlnets []string
	compatible_loras       []string
	ready_preprocessors    []string
}

pub struct PromptAssistControlNetUnit {
pub:
	model          string
	preprocessor   string
	weight         f64
	guidance_start f64
	guidance_end   f64
	control_mode   string
	source         string
}

pub struct PromptAssistLoraSuggestion {
pub:
	name   string
	weight f64
}

pub struct PromptAssistMaskParams {
pub:
	feather                  int
	expand                   int
	invert_mask              bool
	preserve_mask_polarity   bool
	inpaint_fill             string
	inpaint_full_res         bool
	inpaint_full_res_padding int
}

pub struct PlanEditRawMaskParams {
pub mut:
	feather                  int
	has_feather              bool
	expand                   int
	has_expand               bool
	invert_mask              bool
	has_invert_mask          bool
	inpaint_fill             string
	inpaint_full_res         bool
	has_inpaint_full_res     bool
	inpaint_full_res_padding int
	has_full_res_padding     bool
}

pub struct PlanEditRawCnUnit {
pub mut:
	model          string
	preprocessor   string
	weight         f64
	has_weight     bool
	guidance_start f64
	has_g_start    bool
	guidance_end   f64
	has_g_end      bool
	control_mode   string
	source         string
}

pub struct PromptAssistReviewCtx {
pub:
	pass_index            int = 1
	max_passes            int = 8
	has_orig_image        bool
	history               string
	original_prompt       string
	chat_history          string
	user_feedback         string
	active_controlnets    string
	named_refs_summary    string
	workflow_plan_summary string
	current_step_index    int
	layer_stack_summary   string
	mask_mime             string
	mask_b64              string
	ref_mimes             []string
	ref_b64s              []string
	ref_labels            []string
	strict_retry          bool
}

pub fn normalize_prompt_assist_cn_source(raw string) string {
	norm := normalize_prompt_assist_source_id(raw)
	return if norm.len > 0 { norm } else { 'original' }
}

fn parse_prompt_assist_active_cns(raw json2.Any) !string {
	if raw is json2.Null {
		return ''
	}
	if raw !is []json2.Any {
		return error('active_controlnets must be an array')
	}
	mut items := []string{}
	for i, item in raw.as_array() {
		if i >= prompt_assist_max_active_cns {
			break
		}
		if item is string {
			s := item.trim_space()
			if s.len > 0 {
				items << utf8_truncate_bytes(s, 256)
			}
		} else if item is map[string]json2.Any {
			im := item.as_map()
			name := if mv := im['model'] {
				if mv !is json2.Null { mv.str().trim_space() } else { '' }
			} else if nv := im['name'] {
				if nv !is json2.Null { nv.str().trim_space() } else { '' }
			} else {
				''
			}
			pre := if pv := im['preprocessor'] {
				if pv !is json2.Null { pv.str().trim_space().to_lower() } else { 'none' }
			} else {
				'none'
			}
			wt := if wv := im['weight'] {
				if infra.json_is_numeric(wv) { wv.f64() } else { 0.55 }
			} else {
				0.55
			}
			src := if sv := im['source'] {
				if sv !is json2.Null {
					normalize_prompt_assist_cn_source(sv.str())
				} else {
					'original'
				}
			} else {
				'original'
			}
			if name.len > 0 {
				items << '${utf8_truncate_bytes(name, 160)} (${pre}, weight=${wt:.2f}, source=${src})'
			}
		} else if item !is json2.Null {
			return error('active_controlnets entries must be strings or objects')
		}
	}
	return utf8_truncate_bytes(items.join('; '), 2048)
}

fn parse_prompt_assist_region_tuple(arr []json2.Any, label string) ?PromptAssistRegion {
	if arr.len != 4 {
		return none
	}
	mut raw_vals := [4]f64{}
	for i, el in arr {
		if !infra.json_is_numeric(el) {
			return none
		}
		fv := el.f64()
		if math.is_nan(fv) || math.is_inf(fv, 0) || fv > 1.0 {
			return none
		}
		raw_vals[i] = fv
	}
	x1 := prompt_assist_clamp_unit(raw_vals[0])
	y1 := prompt_assist_clamp_unit(raw_vals[1])
	x2 := prompt_assist_clamp_unit(raw_vals[2])
	y2 := prompt_assist_clamp_unit(raw_vals[3])
	if x2 <= x1 || y2 <= y1 {
		return none
	}
	return PromptAssistRegion{
		label: label
		x1:    x1
		y1:    y1
		x2:    x2
		y2:    y2
	}
}

pub fn parse_prompt_assist_regions(any json2.Any) []PromptAssistRegion {
	if any !is []json2.Any {
		return []PromptAssistRegion{}
	}
	arr := any.as_array()
	// Accept flat 4-number array [x1, y1, x2, y2].
	if arr.len == 4 && arr[0] !is map[string]json2.Any && arr[0] !is []json2.Any {
		if rg := parse_prompt_assist_region_tuple(arr, 'region') {
			return [rg]
		}
		return []PromptAssistRegion{}
	}
	mut out := []PromptAssistRegion{}
	for item in arr {
		if out.len >= prompt_assist_max_regions {
			break
		}
		if item is map[string]json2.Any {
			rm := item.as_map()
			lbl := if v := rm['label'] {
				if v is json2.Null { 'object' } else { v.str().trim_space() }
			} else {
				'object'
			}
			rx1 := if v := rm['x1'] { v.f64() } else { 0.0 }
			ry1 := if v := rm['y1'] { v.f64() } else { 0.0 }
			rx2 := if v := rm['x2'] { v.f64() } else { 0.0 }
			ry2 := if v := rm['y2'] { v.f64() } else { 0.0 }
			if math.is_nan(rx1) || math.is_inf(rx1, 0) || rx1 > 1.0 || math.is_nan(ry1)
				|| math.is_inf(ry1, 0) || ry1 > 1.0 || math.is_nan(rx2) || math.is_inf(rx2, 0)
				|| rx2 > 1.0 || math.is_nan(ry2) || math.is_inf(ry2, 0) || ry2 > 1.0 {
				continue
			}
			x1 := prompt_assist_clamp_unit(rx1)
			y1 := prompt_assist_clamp_unit(ry1)
			x2 := prompt_assist_clamp_unit(rx2)
			y2 := prompt_assist_clamp_unit(ry2)
			if x2 <= x1 || y2 <= y1 {
				continue
			}
			out << PromptAssistRegion{
				label: if lbl.len > 0 { lbl } else { 'object' }
				x1:    x1
				y1:    y1
				x2:    x2
				y2:    y2
			}
		} else if item is []json2.Any {
			if rg := parse_prompt_assist_region_tuple(item.as_array(), 'region_${out.len + 1}') {
				out << rg
			}
		}
	}
	return out
}

fn build_prompt_assist_vision_content(action string, text string, img_mime string, img_b64 string, orig_img_mime string, orig_img_b64 string, rev &PromptAssistReviewCtx) string {
	use_vision := action in ['describe', 'plan_edit', 'review_edit', 'detect_regions']
		&& (img_b64.len > 0 || rev.mask_b64.len > 0 || rev.ref_b64s.len > 0)
	if !use_vision {
		return wire.jstr(text)
	}
	mut parts := ['{"type":"text","text":${wire.jstr(text)}}']
	mut img_num := 0
	if img_b64.len > 0 {
		img_num++
		main_lbl := if action == 'review_edit' {
			'latest edited / After'
		} else {
			'source/original'
		}
		parts << '{"type":"text","text":${wire.jstr('Image ${img_num} (${main_lbl}):')}}'
		parts << '{"type":"image_url","image_url":{"url":${wire.jstr('data:${img_mime};base64,${img_b64}')}}}'
	}
	if action == 'review_edit' && orig_img_b64.len > 0 {
		img_num++
		parts << '{"type":"text","text":${wire.jstr('Image ${img_num} (original source / Before):')}}'
		parts << '{"type":"image_url","image_url":{"url":${wire.jstr('data:${orig_img_mime};base64,${orig_img_b64}')}}}'
	}
	if rev.mask_b64.len > 0 {
		img_num++
		parts << '{"type":"text","text":${wire.jstr('Image ${img_num} (active inpaint mask — white=edit, black=keep):')}}'
		parts << '{"type":"image_url","image_url":{"url":${wire.jstr('data:${rev.mask_mime};base64,${rev.mask_b64}')}}}'
	}
	for idx, rb in rev.ref_b64s {
		if rb.len > 0 {
			img_num++
			rm := if idx < rev.ref_mimes.len { rev.ref_mimes[idx] } else { 'image/png' }
			rlbl := prompt_assist_image_label_for_ref(idx, rev)
			parts << '{"type":"text","text":${wire.jstr('Image ${img_num} (${rlbl}):')}}'
			parts << '{"type":"image_url","image_url":{"url":${wire.jstr('data:${rm};base64,${rb}')}}}'
		}
	}
	return '[${parts.join(',')}]'
}

pub fn normalize_prompt_assist_chat_history(raw json2.Any) !string {
	if raw is json2.Null {
		return ''
	}
	if raw !is []json2.Any {
		return error('chat_history must be an array')
	}
	mut lines := []string{}
	mut total_len := 0
	for i, item in raw.as_array() {
		if i >= prompt_assist_max_chat_items || total_len >= prompt_assist_max_chat_total_len {
			break
		}
		if item !is map[string]json2.Any {
			return error('chat_history entries must be objects')
		}
		im := item.as_map()
		role_any := im['role'] or { return error('chat_history entry missing role') }
		if role_any !is string {
			return error('chat_history role must be a string')
		}
		role := role_any.str().trim_space().to_lower()
		label := match role {
			'user' { 'User' }
			'assistant' { 'Assistant' }
			else { return error('chat_history role must be user or assistant') }
		}
		text_any := im['text'] or { return error('chat_history entry missing text') }
		if text_any !is string {
			return error('chat_history text must be a string')
		}
		raw_text := text_any.str().trim_space()
		if raw_text.len == 0 {
			continue
		}
		clean := utf8_truncate_bytes(raw_text, prompt_assist_max_chat_entry_len)
		line := '${label}: ${clean}'
		lines << line
		total_len += line.len + 1
	}
	if lines.len == 0 {
		return ''
	}
	return utf8_truncate_bytes(lines.join('\n'), prompt_assist_max_chat_total_len)
}

pub struct PlanEditRawLora {
pub:
	name       string
	weight     f64
	has_weight bool
}

pub struct PlanEditRawInput {
pub:
	raw_steps         int
	has_steps         bool
	raw_cfg           f64
	has_cfg           bool
	raw_strength      f64
	has_strength      bool
	raw_sampler       string
	raw_scheduler     string
	raw_clip_skip     int
	has_clip_skip     bool
	raw_guidance      string
	raw_edit_mode     string
	raw_mask_params   PlanEditRawMaskParams
	raw_controlnets   []PlanEditRawCnUnit
	raw_loras         []PlanEditRawLora
	regions            []PromptAssistRegion
	has_mask_shapes    bool
	has_composite_ops  bool
	has_editor_ops     bool
	has_sel_editor_ops bool
}

fn workflow_plan_has_unfinished(steps []PromptAssistWorkflowStep) bool {
	for st in steps {
		s := st.status.trim_space().to_lower()
		if s == 'pending' || s == 'active' {
			return true
		}
	}
	return false
}

pub struct PlanEditNormalized {
pub:
	edit_mode   string
	regions     []PromptAssistRegion
	mask_params PromptAssistMaskParams
	sp_parts    []string
	cn_parts    []string
	cns_json    string
	loras_json  string
}

fn sanitize_prompt_assist_names(raw []string, max_items int) []string {
	mut out := []string{}
	for item in raw {
		if out.len >= max_items {
			break
		}
		name := item.trim_space()
		if name.len == 0 || name.len > prompt_assist_max_model_len {
			continue
		}
		if name !in out {
			out << name
		}
	}
	return out
}

fn sanitize_prompt_assist_controlnets(raw []string) []string {
	return sanitize_prompt_assist_names(raw, prompt_assist_max_controlnets)
}

pub fn resolve_prompt_assist_ready_preprocessors(extra_ready []string) []string {
	mut extra_set := map[string]bool{}
	for r in extra_ready {
		n := r.trim_space().to_lower()
		if n.len > 0 {
			extra_set[n] = true
		}
	}
	mut out := []string{}
	for info in preproc.all_preprocessors() {
		name := info.name.trim_space().to_lower()
		if name.len == 0 || name in out {
			continue
		}
		if !info.needs_neural_weights || extra_set[name] {
			out << name
		}
	}
	return out
}

pub fn unready_neural_preprocessors(ready []string) []string {
	mut blocked := []string{}
	for info in preproc.all_preprocessors() {
		if info.needs_neural_weights {
			name := info.name.trim_space().to_lower()
			if name.len > 0 && name !in ready && name !in blocked {
				blocked << name
			}
		}
	}
	return blocked
}

fn is_ascii_alnum(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
}

fn has_word_token(s string, tok string) bool {
	if tok.len == 0 || s.len < tok.len {
		return false
	}
	mut start := 0
	for start <= s.len - tok.len {
		rel := s[start..].index(tok) or { return false }
		pos := start + rel
		left_ok := pos == 0 || !is_ascii_alnum(s[pos - 1])
		end := pos + tok.len
		right_ok := end >= s.len || !is_ascii_alnum(s[end])
		if left_ok && right_ok {
			return true
		}
		start = pos + 1
	}
	return false
}

pub fn controlnet_required_neural_preproc(name string) string {
	ln := name.trim_space().to_lower()
	if has_word_token(ln, 'union') || has_word_token(ln, 'fun') || has_word_token(ln, 'promax') {
		return ''
	}
	if ln.contains('depth') {
		return 'depth'
	}
	if ln.contains('openpose') || ln.contains('pose') {
		return 'openpose'
	}
	if ln.contains('normal') {
		return 'normal'
	}
	if ln.contains('seg') {
		return 'seg'
	}
	return ''
}

fn usable_prompt_assist_controlnets(ctx &PromptAssistModelContext) []string {
	mut out := []string{}
	for cn in ctx.compatible_controlnets {
		req := controlnet_required_neural_preproc(cn)
		if req.len > 0 && req !in ctx.ready_preprocessors {
			continue
		}
		out << cn
	}
	return out
}

pub struct PromptAssistCatalogControlNet {
pub:
	name string
	arch string
}

pub struct PromptAssistCatalogSnapshot {
pub:
	enabled      bool
	active_model string
	active_arch  string
	model_arches map[string]string
	controlnets  []PromptAssistCatalogControlNet
	lora_names   []string
	ready_neural []string
}

pub fn resolve_prompt_assist_model_context_with_state(st &PromptAssistState, req_model string, req_arch string, has_mask bool, client_cns []string, client_loras []string) PromptAssistModelContext {
	target_model := req_model.trim_space()
	raw_arch := req_arch.trim_space().to_lower()
	clean_req_arch := if raw_arch == 'unknown' { '' } else { raw_arch }
	mut model_name := target_model
	mut arch := ''
	mut compatible_cns := []string{}
	mut compatible_loras := []string{}
	mut extra_ready := []string{}

	snap := if st != unsafe { nil } && st.read_catalog_snap_fn != unsafe { nil } {
		st.read_catalog_snap_fn()
	} else {
		PromptAssistCatalogSnapshot{}
	}
	engine_ready := snap.enabled
	if engine_ready {
		extra_ready = snap.ready_neural.clone()
		if model_name.len == 0 {
			model_name = snap.active_model.trim_space()
		}
		if target_model.len > 0 {
			if a := snap.model_arches[target_model] {
				if a.len > 0 && a != 'unknown' {
					arch = a.trim_space().to_lower()
				}
			}
		} else if snap.active_arch.len > 0 && snap.active_arch != 'unknown' {
			arch = snap.active_arch.trim_space().to_lower()
		}
		if arch.len == 0 {
			arch = if clean_req_arch.len > 0 {
				clean_req_arch
			} else if st != unsafe { nil } && st.infer_arch_fn != unsafe { nil } {
				st.infer_arch_fn(model_name)
			} else {
				''
			}
		}
		if arch.len > 0 && arch != 'unknown' {
			mut matched := []string{}
			for c in snap.controlnets {
				if c.arch.trim_space().to_lower() == arch && c.name.trim_space().len > 0 {
					matched << c.name.trim_space()
				}
			}
			compatible_cns = sanitize_prompt_assist_controlnets(matched)
		}
		compatible_loras = sanitize_prompt_assist_names(snap.lora_names, prompt_assist_max_loras)
	}

	if !engine_ready {
		arch = if clean_req_arch.len > 0 {
			clean_req_arch
		} else if st != unsafe { nil } && st.infer_arch_fn != unsafe { nil } {
			st.infer_arch_fn(model_name)
		} else {
			''
		}
		compatible_cns = sanitize_prompt_assist_controlnets(client_cns)
		compatible_loras = sanitize_prompt_assist_names(client_loras, prompt_assist_max_loras)
	}

	defs := core.recommended_image_defaults(model_name, arch)
	return PromptAssistModelContext{
		model_name:             model_name
		arch:                   arch
		is_distilled:           defs.is_distilled
		width:                  defs.width
		height:                 defs.height
		steps:                  defs.steps
		cfg_scale:              defs.cfg_scale
		sampler:                defs.sampler.str()
		scheduler:              defs.scheduler.str()
		valid_schedulers:       defs.valid_schedulers.clone()
		supports_clip_skip:     defs.supports_clip_skip
		has_mask:               has_mask
		compatible_controlnets: compatible_cns
		compatible_loras:       compatible_loras
		ready_preprocessors:    resolve_prompt_assist_ready_preprocessors(extra_ready)
	}
}

fn find_exact_controlnet(cns []string, keyword string) string {
	kw := keyword.trim_space().to_lower()
	if kw.len == 0 {
		return ''
	}
	for name in cns {
		if name.to_lower().contains(kw) {
			return name
		}
	}
	return ''
}

pub fn find_matching_controlnet(cns []string, preproc_name string) string {
	p := preproc_name.trim_space().to_lower()
	if p.len == 0 || p == 'none' || cns.len == 0 {
		return ''
	}
	exact := find_exact_controlnet(cns, p)
	if exact.len > 0 {
		return exact
	}
	if p == 'openpose' {
		pose := find_exact_controlnet(cns, 'pose')
		if pose.len > 0 {
			return pose
		}
	}
	for name in cns {
		ln := name.to_lower()
		if has_word_token(ln, 'union') || has_word_token(ln, 'fun') || has_word_token(ln, 'promax') {
			return name
		}
	}
	return ''
}

fn prompt_assist_default_strength(ctx &PromptAssistModelContext) f64 {
	return if ctx.has_mask {
		0.85
	} else if ctx.arch in ['sd15', 'sdxl'] {
		0.60
	} else {
		0.70
	}
}

fn finite_or_f64(v f64, present bool, fallback f64) f64 {
	return if present && !math.is_nan(v) && !math.is_inf(v, 0) { v } else { fallback }
}

fn clamp_f64(v f64, lo f64, hi f64) f64 {
	return if v < lo {
		lo
	} else if v > hi {
		hi
	} else {
		v
	}
}

fn clamp_int(v int, lo int, hi int) int {
	return if v < lo {
		lo
	} else if v > hi {
		hi
	} else {
		v
	}
}

pub fn normalize_prompt_assist_guidance_mode(raw string) string {
	g := raw.trim_space().to_lower()
	return match g {
		'cfg', 'cfg_zero_star', 'apg', 'pag', 'nag' { g }
		'standard', 'cfg_rescale' { 'cfg' }
		'cfg_zero', 'cfg-zero-star' { 'cfg_zero_star' }
		else { '' }
	}
}

fn normalize_prompt_assist_control_mode(raw string) string {
	return match raw.trim_space().to_lower() {
		'prompt', 'prompt_priority' { 'prompt' }
		'controlnet', 'control', 'control_priority' { 'controlnet' }
		else { 'balanced' }
	}
}

fn compute_total_region_area(regions []PromptAssistRegion) f64 {
	mut area := 0.0
	for r in regions {
		w := clamp_f64(r.x2 - r.x1, 0.0, 1.0)
		h := clamp_f64(r.y2 - r.y1, 0.0, 1.0)
		area += w * h
	}
	return clamp_f64(area, 0.0, 1.0)
}

fn parse_raw_cn_unit(cm map[string]json2.Any) PlanEditRawCnUnit {
	mut u := PlanEditRawCnUnit{}
	if pv := cm['preprocessor'] {
		if pv !is json2.Null {
			u.preprocessor = pv.str().trim_space()
		}
	}
	if mv := cm['model'] {
		if mv !is json2.Null {
			u.model = mv.str().trim_space()
		}
	}
	if wv := cm['weight'] {
		if infra.json_is_numeric(wv) {
			u.weight = wv.f64()
			u.has_weight = true
		}
	}
	if sv := cm['guidance_start'] {
		if infra.json_is_numeric(sv) {
			u.guidance_start = sv.f64()
			u.has_g_start = true
		}
	}
	if ev := cm['guidance_end'] {
		if infra.json_is_numeric(ev) {
			u.guidance_end = ev.f64()
			u.has_g_end = true
		}
	}
	if modv := cm['control_mode'] {
		if modv !is json2.Null {
			u.control_mode = modv.str().trim_space()
		}
	}
	if srcv := cm['source'] {
		if srcv !is json2.Null {
			u.source = srcv.str().trim_space()
		}
	}
	return u
}

fn parse_raw_mask_params(mm map[string]json2.Any) PlanEditRawMaskParams {
	mut mp := PlanEditRawMaskParams{}
	if fv := mm['feather'] {
		if infra.json_is_numeric(fv) {
			mp.feather = fv.int()
			mp.has_feather = true
		}
	}
	if ev := mm['expand'] {
		if infra.json_is_numeric(ev) {
			mp.expand = ev.int()
			mp.has_expand = true
		}
	}
	if iv := mm['invert_mask'] {
		if iv is bool {
			mp.invert_mask = iv
			mp.has_invert_mask = true
		}
	}
	if fill_v := mm['inpaint_fill'] {
		if fill_v !is json2.Null {
			mp.inpaint_fill = fill_v.str().trim_space().to_lower()
		}
	}
	if fr_v := mm['inpaint_full_res'] {
		if fr_v is bool {
			mp.inpaint_full_res = fr_v
			mp.has_inpaint_full_res = true
		}
	}
	if pad_v := mm['inpaint_full_res_padding'] {
		if infra.json_is_numeric(pad_v) {
			mp.inpaint_full_res_padding = pad_v.int()
			mp.has_full_res_padding = true
		}
	}
	return mp
}

fn parse_raw_loras(any json2.Any) []PlanEditRawLora {
	if any !is []json2.Any {
		return []PlanEditRawLora{}
	}
	mut out := []PlanEditRawLora{}
	for item in any.as_array() {
		if out.len >= prompt_assist_max_loras {
			break
		}
		if item !is map[string]json2.Any {
			continue
		}
		lm := item.as_map()
		name := if nv := lm['name'] {
			if nv !is json2.Null { nv.str().trim_space() } else { '' }
		} else {
			''
		}
		if name.len == 0 {
			continue
		}
		mut w := 0.70
		mut has_w := false
		if wv := lm['weight'] {
			if infra.json_is_numeric(wv) {
				w = wv.f64()
				has_w = true
			}
		}
		out << PlanEditRawLora{
			name:       name
			weight:     w
			has_weight: has_w
		}
	}
	return out
}

fn format_cn_unit_json(u PromptAssistControlNetUnit) string {
	return '{"model":${wire.jstr(u.model)},"preprocessor":${wire.jstr(u.preprocessor)},"weight":${u.weight:.2f},"guidance_start":${u.guidance_start:.2f},"guidance_end":${u.guidance_end:.2f},"control_mode":${wire.jstr(u.control_mode)},"source":${wire.jstr(u.source)}}'
}

fn format_mask_params_json(mp PromptAssistMaskParams) string {
	extra := if mp.preserve_mask_polarity { ',"preserve_mask_polarity":true' } else { '' }
	return '{"feather":${mp.feather},"expand":${mp.expand},"invert_mask":${mp.invert_mask}${extra},"inpaint_fill":${wire.jstr(mp.inpaint_fill)},"inpaint_full_res":${mp.inpaint_full_res},"inpaint_full_res_padding":${mp.inpaint_full_res_padding}}'
}

fn prompt_assist_example_cn_json(ctx &PromptAssistModelContext, usable_cns []string) (string, string) {
	if ctx.has_mask || usable_cns.len == 0 {
		return '{"preprocessor":"none","weight":0.55,"source":"original"}', '[]'
	}
	model_name := usable_cns[0]
	ln := model_name.to_lower()
	is_union := has_word_token(ln, 'union') || has_word_token(ln, 'fun')
		|| has_word_token(ln, 'promax')
	mut pre := ''
	if !is_union {
		for cand in ['depth', 'normal', 'canny', 'softedge', 'lineart', 'tile', 'mlsd', 'scribble',
			'openpose', 'seg'] {
			if ln.contains(cand) && cand in ctx.ready_preprocessors {
				pre = cand
				break
			}
		}
	}
	if pre.len == 0 {
		for cand in ['softedge', 'depth', 'canny', 'lineart', 'tile', 'normal', 'scribble', 'mlsd'] {
			if cand in ctx.ready_preprocessors {
				pre = cand
				break
			}
		}
	}
	if pre.len == 0 {
		return '{"preprocessor":"none","weight":0.55,"source":"original"}', '[]'
	}
	unit := '{"model":${wire.jstr(model_name)},"preprocessor":${wire.jstr(pre)},"weight":0.55,"guidance_start":0.00,"guidance_end":0.75,"control_mode":"balanced","source":"original"}'
	return unit, '[${unit}]'
}

pub fn prompt_assist_edit_rules(ctx &PromptAssistModelContext, is_review bool, rev &PromptAssistReviewCtx) string {
	usable_cns := usable_prompt_assist_controlnets(ctx)
	cn_list := if usable_cns.len > 0 { usable_cns.join(', ') } else { 'none' }
	ready_list := if ctx.ready_preprocessors.len > 0 {
		ctx.ready_preprocessors.join(', ')
	} else {
		'none'
	}
	blocked := unready_neural_preprocessors(ctx.ready_preprocessors)
	lora_list := if ctx.compatible_loras.len > 0 { ctx.compatible_loras.join(', ') } else { 'none' }
	sched_list := if ctx.valid_schedulers.len > 0 {
		ctx.valid_schedulers.join(', ')
	} else {
		ctx.scheduler
	}
	mut sb := strings.new_builder(1536)
	if is_review {
		cmp_note := if rev.has_orig_image {
			'Compare the FIRST image (latest edited / After) against the SECOND image (original source / Before) relative to BOTH the Original prompt and User instruction, plus prior pass history. '
		} else {
			'Inspect the latest edited image relative to BOTH the Original prompt and User instruction, plus prior pass history. '
		}
		rem := if rev.max_passes > rev.pass_index { rev.max_passes - rev.pass_index } else { 0 }
		sb.write_string('Pass ${rev.pass_index} of ${rev.max_passes} (${rem} remaining). ${cmp_note}')
		if rev.history.len > 0 {
			sb.write_string('Prior history: ${rev.history} ')
		}
		if rem > 0 {
			sb.write_string('You are reviewing the result of pass ${rev.pass_index} and still have ${rem} edit pass(es) available — do NOT mark "satisfied":true unless the user goal is genuinely achieved. ')
		}
		sb.write_string('If ControlNet is fighting the edit or the output looks garbled, over-baked, or ghosted, explicitly drop ControlNet ("suggested_controlnets":[]) or reduce its weight/guidance_end, adjust strength/cfg_scale, or refine "regions" masking. ')
		sb.write_string('Update "workflow_plan" step statuses ("done"/"active"/"pending"/"skipped"/"failed") and "current_step_index", advancing or inserting corrective steps as needed; do NOT mark "satisfied":true while required planned steps remain "pending" or "active". ')
		sb.write_string('Populate "base_image", "save_references" (isolating good parts with normalized [0.0,1.0] "region":{"x1","y1","x2","y2"}), and "composite_ops" (normalized [0.0,1.0] "src_region"/"dst_region", "feather" 0..64, "opacity" 0.0..1.0, "protect":true to lock unchanged pixels or false to paste from ref for harmonization) whenever selecting, preserving, or transferring parts across images. ')
		sb.write_string('If remaining issues are color/lighting/contrast/sharpness/framing/text/layer adjustments, fix them directly with "editor_ops" (and "skip_diffusion":true when no new content needs regenerating) instead of running another diffusion pass. ')
		sb.write_string('Decide whether the edit goal is completely achieved ("satisfied":true) or needs one more corrective pass ("satisfied":false with "remaining_goal" describing what still needs fixing and a full next-pass edit plan). ')
	} else {
		sb.write_string('For multi-part or compositional edits, emit the full ordered "workflow_plan" upfront (steps 1..N, marking step 1 "active" and remaining "pending", with "current_step_index":1) alongside Pass 1 executable params, and populate "base_image", "save_references", and "composite_ops" whenever selecting, isolating, or transferring parts from reference images. ')
	}
	sb.write_string('CRITICAL PROMPT RULES (ALL architectures: sd15, sdxl, qwen_image_21, flux1, sd35): NEVER parrot or copy the user instruction verbatim, and NEVER put meta-jargon ("ref_1", "cut out from", "from the reference", "edit the image", "replace X with Y") inside "prompt". ALWAYS visually inspect the attached image(s) and write a rich, concrete visual description of the desired final scene. ')
	sb.write_string('Preserve every detail of the original image AND original prompt that was not requested to change. ')
	sb.write_string('If "Latest user correction:" is present, explicitly prioritize it over earlier plans; respect "Conversation history:" when planning or reviewing the next edit pass. ')
	sb.write_string('Active target: model="${ctx.model_name}", arch="${ctx.arch}", is_distilled=${ctx.is_distilled}, has_mask=${ctx.has_mask}, auto_mask_active=${ctx.auto_mask_active}, supports_clip_skip=${ctx.supports_clip_skip}. ')
	sb.write_string('Recommended defaults: steps=${ctx.steps}, cfg_scale=${ctx.cfg_scale:.2f}, sampler="${ctx.sampler}", scheduler="${ctx.scheduler}", valid_schedulers=[${sched_list}]. ')
	sb.write_string('Compatible ControlNets: [${cn_list}]. Compatible LoRAs: [${lora_list}]. ')
	sb.write_string('Ready preprocessors: [${ready_list}]. ')
	if blocked.len > 0 {
		sb.write_string('FORBIDDEN preprocessors (neural weights not configured — DO NOT USE): [${blocked.join(', ')}]. ')
	}
	sb.write_string('You have full Photoshop + Diffusion art-director control: ')
	sb.write_string('(1) Localized edits (!has_mask) -> emit "edit_mode":"inpaint" with tight contour-hugging "mask_shapes" (polygon/ellipse/round_rect; ellipse={"type":"ellipse","cx":0.5,"cy":0.5,"rx":0.15,"ry":0.20} where rx/ry are half-width/half-height radii <=0.5, NEVER full width/height/diameters or x2/y2) and "regions" matching real visual coords (normalized [0.0,1.0]; NEVER dummy 0.25..0.75, NEVER add a [0,0,1,1] full-canvas box alongside localized regions!), "invert_mask":false, "feather":16..28, "expand":4..12, "inpaint_full_res":true when area<35% (else false), "inpaint_fill":"original" (refinements/edits) or "fill_blur" (large removals/major replacements/blending), strength 0.72..0.92. ')
	sb.write_string('Background swap (!has_mask) -> put the FOREGROUND SUBJECT box to KEEP in "regions" (NEVER put the sky/background in "regions" when invert_mask=true!), "edit_mode":"inpaint", "invert_mask":true, "inpaint_fill":"fill_blur", "inpaint_full_res":false, "feather":16, strength 0.85..0.95. ')
	sb.write_string('Global change (!has_mask) -> "edit_mode":"img2img", omit "regions". Color/lighting/contrast/hue/saturation shifts -> emit a "kind":"adjustment" layer ("adjust":{"brightness":0,"contrast":0,"saturation":0,"hue_deg":0,"exposure":0,"gamma":1.0}, signed -1..1 deltas where 0=neutral). Graphics/badges/logos/frames/text -> emit "kind":"vector" ("shapes":[...]) or sanitized "kind":"svg" ("svg":"<svg xmlns=\\"http://www.w3.org/2000/svg\\" ...>...</svg>", local url(#id) allowed, NO scripts/external URLs/handlers); set "skip_diffusion":true for pure Photoshop composition passes. ')
	sb.write_string('Actively match installed ControlNets (openpose, depth, normal, softedge, lineart, canny, seg, tile, inpaint, Qwen Union + best ready preprocessor); omit ControlNet only for pure object removals or drastic silhouette changes where old edges cause ghosting. ')
	sb.write_string('Qwen-Image-2.1-Fun-Controlnet-Union is an all-in-one multi-mode Union ControlNet — actively select it with the best matching ready preprocessor (softedge, lineart, canny, depth, normal, tile, scribble, mlsd) whenever guiding structure, pose, geometry, layout, lighting, or detail. ')
	sb.write_string('Manual mask (has_mask=true) -> "edit_mode":"inpaint", omit "regions"/"mask_shapes" (existing active mask is preserved untouched). ')
	sb.write_string('MULTI-PASS SKETCH & PART RULES: (a) Cleanup first: when asked to clean up or refine rough lineart/sketches, Step 1 MUST be deterministic ("edit_mode":"composite","skip_diffusion":true) using editor_ops (tone.desaturate+tone.levels+fx.sharpen; draw.stroke(mode:"eraser")/draw.heal to clean unwanted or heavy strokes). (b) Geometry, proportions & symmetry before rendering: execute any requested proportion, alignment, or symmetry edits deterministically first ("edit_mode":"composite","skip_diffusion":true) using xform.liquify (mode:"pinch"/"push" with cx,cy,dx,dy,radius,strength), draw.clone or xform.basic(flip_h) for mirrored symmetry, sel.shape+xform.basic, or xform.perspective; add missing details with a tight localized "inpaint" mask rather than full-canvas img2img. (c) Regional multi-pass rendering: decompose multi-part subjects into sequential narrow "inpaint" passes using tight mask_shapes (polygon/ellipse) or sel.shape(mode="lasso"), NOT one full-canvas img2img pass. (d) Foreground-preserving background: run a final "inpaint" pass using sel.subject (+ optional sel.modify grow/feather) with invert_mask:true, inpaint_fill:"fill_blur", inpaint_full_res:false. (e) SVG/vector output: when the user asks for SVG/vector output or to convert/redraw an image as SVG, emit a deterministic "edit_mode":"composite","skip_diffusion":true step with a "kind":"svg" layer in composite_ops (or editor_ops op:"svg" with full <svg xmlns="http://www.w3.org/2000/svg" ...>...</svg>) instead of substituting a raster line-art filter. ')
	sb.write_string('(2) Multi-ControlNet ("suggested_controlnets", up to 2 compatible CNs; echoed in "suggested_controlnet" as first unit): {"model":"<exact CN>","preprocessor":"<ready preprocessor>","weight":0.55,"guidance_start":0.0,"guidance_end":0.80,"control_mode":"balanced|prompt|controlnet","source":"original|latest|<ref_name>"}. Use "source":"original" (default), "latest", or a saved named reference to lock pose/edges. ')
	sb.write_string('Extra references ("ref_1",...) & Photoshop layer stack ("save_references","base_image","composite_ops"/"layers", max 12; top-level "mask_shapes"): isolate ONLY the needed element via "kind":"ref", tight "src_region", contour "mask_shapes", "cutout_bg":true, "dst_region", 2D "transform", color-matching "adjust", "blend_mode" (30 Photoshop modes), and describe its visual appearance (never "ref_1") in "prompt". ALL coords (top-level "mask_shapes", per-layer "op.mask_shapes" on "kind":"ref" ops, "src_region", "dst_region", and "regions") MUST ALWAYS be full-image normalized [0.0,1.0] relative to the referenced full image (same frame — NEVER crop-relative to "src_region", never >1.0). For "kind":"ref" layers placing a region at "dst_region" from "original"/"latest", ALWAYS emit a tight "src_region" (matching "dst_region" when preserving/editing in place) so the full image is never shrunk into "dst_region". "protect":true locks unchanged pixels; "protect":false pastes from ref for harmonization. Set "edit_mode":"composite" when applying layers without mask/regions. ')
	sb.write_string('SCAN-TO-ART ROUTING: match input medium to preprocessor (loose pencil -> "scribble"; clean ink/tight pencil -> "lineart"; manga/anime -> "lineart" or "softedge"; shaded 3D -> "depth" ONLY if ready). Recommended ControlNet weight 0.65..0.85, guidance_end 0.60..0.75 (dual-CN: lineart ~0.60 + depth ~0.35). Pony caution: "openpose" is unreliable on Pony base models. For scan colorization/rendering, include negative_prompt terms "sketch, pencil, monochrome, paper texture, scan artifacts". Note: direct raw lineart bypass requires invert (white-on-black). ')
	sb.write_string('Workflow plan schema: "workflow_plan":[{"step":1,"title":"...","goal":"...","edit_mode":"img2img|inpaint|composite|generate","base_image":"original|latest|<ref_name>","save_as":"<ref_name>","status":"pending|active|done|skipped|failed"}], "current_step_index":1. ')
	sb.write_string(prompt_assist_editor_ops_rules())
	sb.write_string('(3) Generation controls ("suggested_params"): steps, cfg_scale, strength, sampler, scheduler, optional clip_skip (only when supports_clip_skip=true), optional guidance_mode ("cfg"|"cfg_zero_star"|"apg"|"pag"|"nag"). ')
	sb.write_string('(4) Compatible LoRAs ("suggested_loras"): [{"name":"<exact installed lora>","weight":0.70}] ONLY from Compatible LoRAs. ')
	if ctx.arch in ['sd15', 'sdxl'] {
		sb.write_string('For ${ctx.arch}: write a COMPLETE VISUAL DESCRIPTION of the desired edited image (NOT an imperative instruction), and include a strong negative_prompt. ')
		if ctx.is_distilled {
			sb.write_string('Distilled checkpoint: 6-8 steps, cfg_scale 1.8-2.5, sampler "dpmpp_2m", scheduler "karras". ')
		} else {
			sb.write_string('Undistilled base checkpoint: 20-30 steps, cfg_scale 6.5-7.5, sampler "dpmpp_2m", scheduler "karras". ')
		}
		if !ctx.has_mask && usable_cns.len > 0 {
			sb.write_string('Actively match the edit goal to installed compatible ControlNets: depth/normal for 3D geometry & lighting, softedge/lineart/canny for contours & composition, tile for detail/refinement/upscaling, mlsd for architecture, inpaint for masked edits, scribble for rough guides, openpose when ready, and ip2p/shuffle when appropriate. Use weight 0.45..0.65 and lower guidance_end 0.50..0.75 for localized/partial edits so ControlNet guides cleanly without ghosting (strength 0.50..0.75); omit ControlNet only for pure object removals or drastic silhouette changes. ')
		}
	} else if ctx.arch == 'qwen_image_21' && ctx.is_distilled {
		sb.write_string('Qwen-Image-2.1 Turbo (distilled): cfg_scale=1.0, steps=8, sampler="euler", scheduler="flow_match_turbo", strength 0.55..0.80. ')
	} else {
		sb.write_string('Keep scheduler within valid_schedulers and only pick ControlNets from Compatible ControlNets. ')
	}
	ex_cn_obj, ex_cns_arr := prompt_assist_example_cn_json(ctx, usable_cns)
	ex_mode := if ctx.has_mask { 'inpaint' } else { 'img2img' }
	ex_strength := prompt_assist_default_strength(ctx)
	ex_clip := if ctx.supports_clip_skip { ',"clip_skip":2' } else { '' }
	rev_prefix := if is_review { '"satisfied":false,"remaining_goal":"...",' } else { '' }
	sb.write_string('OUTPUT FORMAT — Respond ONLY with ONE MINIFIED single-line JSON object (NO indentation, NO newlines, NO prose). OMIT all default/empty fields (omit identity transform, neutral adjust, empty save_references/suggested_loras/mask_shapes/regions, and omit label on src_region/dst_region). Keep "notes"<=25 words. Required minimal schema (add "regions","mask_shapes","layers" when used): {${rev_prefix}"edit_mode":${wire.jstr(ex_mode)},"prompt":"<concrete visual description>","negative_prompt":"...","mask_params":{"feather":20,"expand":8,"invert_mask":false,"inpaint_fill":"original","inpaint_full_res":false,"inpaint_full_res_padding":32},"suggested_params":{"steps":${ctx.steps},"cfg_scale":${ctx.cfg_scale:.2f},"strength":${ex_strength:.2f},"sampler":${wire.jstr(ctx.sampler)},"scheduler":${wire.jstr(ctx.scheduler)}${ex_clip},"guidance_mode":"cfg"},"suggested_controlnet":${ex_cn_obj},"suggested_controlnets":${ex_cns_arr},"base_image":"original","save_references":[],"composite_ops":[],"workflow_plan":[],"current_step_index":0,"editor_ops":[],"skip_diffusion":false,"notes":"..."}.')
	return sb.str()
}

pub fn prompt_assist_plan_edit_rules(ctx &PromptAssistModelContext) string {
	return prompt_assist_edit_rules(ctx, false, &PromptAssistReviewCtx{})
}

pub fn prompt_assist_review_edit_rules(ctx &PromptAssistModelContext, rev &PromptAssistReviewCtx) string {
	return prompt_assist_edit_rules(ctx, true, rev)
}

pub fn normalize_plan_edit(input &PlanEditRawInput, ctx &PromptAssistModelContext) PlanEditNormalized {
	// Never overwrite a user's manual mask with LLM-predicted regions.
	// When >1 regions are returned alongside localized boxes, drop full-canvas catch-all boxes.
	mut regions := if ctx.has_mask && !input.has_sel_editor_ops {
		[]PromptAssistRegion{}
	} else {
		input.regions.clone()
	}
	if regions.len > 1 {
		mut has_local := false
		for rg in regions {
			if (rg.x2 - rg.x1) * (rg.y2 - rg.y1) < 0.95 {
				has_local = true
				break
			}
		}
		if has_local {
			mut kept := []PromptAssistRegion{cap: regions.len}
			for rg in regions {
				if (rg.x2 - rg.x1) * (rg.y2 - rg.y1) >= 0.95 {
					eprintln('[prompt-assist] region_dropped reason=full_canvas_masks_localized label_len=${rg.label.len}')
					continue
				}
				kept << rg
			}
			regions = kept.clone()
		}
	}
	raw_em := input.raw_edit_mode.trim_space().to_lower()
	edit_mode := if ctx.has_mask || regions.len > 0 || input.has_mask_shapes
		|| input.has_sel_editor_ops {
		'inpaint'
	} else if (input.has_composite_ops || input.has_editor_ops) && raw_em == 'composite' {
		'composite'
	} else {
		'img2img'
	}

	// Never clobber a user's manual mask polarity with LLM-predicted invert_mask,
	// clear stale mask flags when normalized edit_mode is not inpaint, and flip
	// invert_mask=false when every region label explicitly names background/sky/backdrop/bg.
	raw_invert := if edit_mode != 'inpaint' || (ctx.has_mask && !input.has_sel_editor_ops) {
		false
	} else if input.raw_mask_params.has_invert_mask {
		input.raw_mask_params.invert_mask
	} else {
		false
	}
	invert_mask := if raw_invert && prompt_assist_regions_all_background_labels(regions) {
		false
	} else {
		raw_invert
	}
	default_feather := if invert_mask { 16 } else { 20 }
	feather := clamp_int(if input.raw_mask_params.has_feather {
		input.raw_mask_params.feather
	} else {
		default_feather
	}, 0, 32)
	expand := clamp_int(if input.raw_mask_params.has_expand {
		input.raw_mask_params.expand
	} else {
		8
	}, -32, 32)
	raw_fill := input.raw_mask_params.inpaint_fill.trim_space().to_lower()
	inpaint_fill := match raw_fill {
		'original' { 'original' }
		'fill_blur', 'fill', 'blur' { 'fill_blur' }
		'latent_noise', 'noise' { 'latent_noise' }
		else {
			if invert_mask { 'fill_blur' } else { 'original' }
		}
	}
	total_area := compute_total_region_area(regions)
	default_full_res := !invert_mask && regions.len > 0 && total_area < 0.35
	inpaint_full_res := if edit_mode != 'inpaint' || invert_mask {
		false
	} else if input.raw_mask_params.has_inpaint_full_res {
		input.raw_mask_params.inpaint_full_res
	} else {
		default_full_res
	}
	full_res_pad := clamp_int(if input.raw_mask_params.has_full_res_padding {
		input.raw_mask_params.inpaint_full_res_padding
	} else {
		32
	}, 0, 256)
	preserve_mask_polarity := ctx.has_mask && !input.has_sel_editor_ops
	mask_params := PromptAssistMaskParams{
		feather:                  feather
		expand:                   expand
		invert_mask:              invert_mask
		preserve_mask_polarity:   preserve_mask_polarity
		inpaint_fill:             inpaint_fill
		inpaint_full_res:         inpaint_full_res
		inpaint_full_res_padding: full_res_pad
	}

	default_sched := if ctx.scheduler.len > 0 { ctx.scheduler } else { 'flow_match_turbo' }
	mut sched := default_sched
	if input.raw_scheduler.trim_space().len > 0 {
		if parsed := core.parse_scheduler_kind(input.raw_scheduler) {
			ps := parsed.str()
			if ctx.valid_schedulers.len == 0 || ps in ctx.valid_schedulers {
				sched = ps
			}
		}
	}

	default_samp := if ctx.sampler.len > 0 { ctx.sampler } else { 'euler' }
	mut samp := default_samp
	if input.raw_sampler.trim_space().len > 0 {
		if parsed := core.parse_sampler_kind(input.raw_sampler) {
			samp = parsed.str()
		}
	}

	mut steps := if input.has_steps { input.raw_steps } else { ctx.steps }
	mut cfg := finite_or_f64(input.raw_cfg, input.has_cfg, f64(ctx.cfg_scale))

	if ctx.is_distilled && ctx.arch == 'qwen_image_21' {
		// Prevent bsz=2 CFG OOM on distilled Turbo checkpoints.
		cfg = 1.0
		steps = clamp_int(steps, 4, 16)
	} else if ctx.is_distilled && ctx.arch in ['sd15', 'sdxl'] {
		cfg = clamp_f64(cfg, 1.0, 3.5)
		steps = clamp_int(steps, 4, 14)
	} else if !ctx.is_distilled && ctx.arch in ['sd15', 'sdxl'] {
		cfg = clamp_f64(if cfg < 3.0 { f64(ctx.cfg_scale) } else { cfg }, 3.0, 15.0)
		steps = clamp_int(if steps < 12 { ctx.steps } else { steps }, 12, 60)
	} else {
		steps = clamp_int(if steps < 1 { ctx.steps } else { steps }, 1, 150)
		cfg = clamp_f64(if cfg < 0.0 { f64(ctx.cfg_scale) } else { cfg }, 0.0, 30.0)
	}

	strength := clamp_f64(finite_or_f64(input.raw_strength, input.has_strength, prompt_assist_default_strength(ctx)),
		0.20, 0.95)

	mut sp_parts := ['"steps":${steps}', '"cfg_scale":${cfg:.2f}', '"strength":${strength:.2f}',
		'"sampler":${wire.jstr(samp)}', '"scheduler":${wire.jstr(sched)}']
	if ctx.supports_clip_skip && input.has_clip_skip {
		cs := clamp_int(input.raw_clip_skip, 0, 12)
		sp_parts << '"clip_skip":${cs}'
	}
	gm := normalize_prompt_assist_guidance_mode(input.raw_guidance)
	if gm.len > 0 {
		sp_parts << '"guidance_mode":${wire.jstr(gm)}'
	}

	// Validate up to 2 compatible ControlNet units using only ready preprocessors.
	usable_cns := usable_prompt_assist_controlnets(ctx)
	mut validated_cns := []PromptAssistControlNetUnit{}
	if usable_cns.len > 0 {
		for raw_u in input.raw_controlnets {
			if validated_cns.len >= prompt_assist_max_suggested_cns {
				break
			}
			mut preproc_name := raw_u.preprocessor.trim_space().to_lower()
			if preproc_name.len == 0 || preproc_name == 'none' {
				continue
			}
			if parsed_p := core.parse_preprocessor_kind(preproc_name) {
				preproc_name = parsed_p.str()
			} else {
				continue
			}
			if preproc_name == 'none' {
				continue
			}
			if preproc_name !in ctx.ready_preprocessors {
				eprintln('[prompt-assist] cn_unit_dropped reason=preprocessor_unready preprocessor=${preproc_name}')
				continue
			}
			mut cn_model := raw_u.model.trim_space()
			if cn_model.len == 0 || cn_model !in usable_cns {
				cn_model = find_matching_controlnet(usable_cns, preproc_name)
				if cn_model.len == 0 {
					continue
				}
			}
			mut dup := false
			for existing in validated_cns {
				if existing.model == cn_model && existing.preprocessor == preproc_name {
					dup = true
					break
				}
			}
			if dup {
				continue
			}
			weight := clamp_f64(finite_or_f64(raw_u.weight, raw_u.has_weight, 0.55), 0.0, 2.0)
			mut g_start := clamp_f64(finite_or_f64(raw_u.guidance_start, raw_u.has_g_start, 0.0),
				0.0, 1.0)
			mut g_end := clamp_f64(finite_or_f64(raw_u.guidance_end, raw_u.has_g_end, 1.0), 0.0, 1.0)
			if g_end < g_start {
				tmp := g_start
				g_start = g_end
				g_end = tmp
			}
			cmode := normalize_prompt_assist_control_mode(raw_u.control_mode)
			src := normalize_prompt_assist_cn_source(raw_u.source)
			validated_cns << PromptAssistControlNetUnit{
				model:          cn_model
				preprocessor:   preproc_name
				weight:         weight
				guidance_start: g_start
				guidance_end:   g_end
				control_mode:   cmode
				source:         src
			}
		}
	}

	mut cn_parts := []string{}
	mut cns_json_items := []string{cap: validated_cns.len}
	for u in validated_cns {
		cns_json_items << format_cn_unit_json(u)
	}
	if validated_cns.len > 0 {
		first := validated_cns[0]
		cn_parts = [
			'"preprocessor":${wire.jstr(first.preprocessor)}',
			'"model":${wire.jstr(first.model)}',
			'"weight":${first.weight:.2f}',
			'"guidance_start":${first.guidance_start:.2f}',
			'"guidance_end":${first.guidance_end:.2f}',
			'"control_mode":${wire.jstr(first.control_mode)}',
			'"source":${wire.jstr(first.source)}',
		]
	} else {
		cn_parts = ['"preprocessor":"none"', '"weight":0.55', '"source":"original"']
	}

	// Strictly validate suggested LoRAs against compatible installed LoRAs.
	mut validated_loras := []PromptAssistLoraSuggestion{}
	mut seen_loras := map[string]bool{}
	for raw_l in input.raw_loras {
		if validated_loras.len >= prompt_assist_max_suggested_loras {
			break
		}
		name := raw_l.name.trim_space()
		if name.len == 0 || name !in ctx.compatible_loras || seen_loras[name] {
			continue
		}
		seen_loras[name] = true
		w := clamp_f64(finite_or_f64(raw_l.weight, raw_l.has_weight, 0.70), 0.0, 2.0)
		validated_loras << PromptAssistLoraSuggestion{
			name:   name
			weight: w
		}
	}
	mut lora_json_items := []string{cap: validated_loras.len}
	for l in validated_loras {
		lora_json_items << '{"name":${wire.jstr(l.name)},"weight":${l.weight:.2f}}'
	}

	return PlanEditNormalized{
		edit_mode:   edit_mode
		regions:     regions
		mask_params: mask_params
		sp_parts:    sp_parts
		cn_parts:    cn_parts
		cns_json:    cns_json_items.join(',')
		loras_json:  lora_json_items.join(',')
	}
}

pub fn build_prompt_assist_upstream_body_ex(model string, action string, ctx &PromptAssistModelContext, prompt string, neg string, instruction string, target_label string, img_mime string, img_b64 string, orig_img_mime string, orig_img_b64 string, rev &PromptAssistReviewCtx) string {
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
	model_field := if model.len > 0 { '"model":${wire.jstr(model)},' } else { '' }
	temp_str := if rev.strict_retry { '0.1' } else { '0.4' }
	return '{${model_field}"temperature":${temp_str},"max_tokens":${prompt_assist_max_tokens},"stream":false,"reasoning_effort":"none","messages":[{"role":"system","content":${wire.jstr(sys_prompt)}},{"role":"user","content":${user_content}}]}'
}
