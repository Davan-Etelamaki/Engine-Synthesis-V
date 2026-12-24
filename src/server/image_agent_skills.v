// Dual-store Image Agent Skills Library (read-only built-in base skills +
// server-persisted JSON store + browser sessionStorage client_skills).
// Atomic .tmp + fsync + rename persistence; zero raw host paths in HTTP responses.
module server

import json2
import net.http
import os
import sync
import time

const image_agent_max_custom_skills = 100
const image_agent_max_skill_title_chars = 120
const image_agent_max_skill_summary_chars = 300
const image_agent_max_skill_body_chars = 8192
const image_agent_max_skill_tags = 10
const image_agent_max_skill_tag_chars = 32
const image_agent_max_skills_file_bytes = 2 * 1024 * 1024

struct ImageAgentSkill {
	id      string
	title   string
	summary string
	body    string
	tags    []string
	source  string // 'base' | 'server' | 'session'
}

@[heap]
struct ImageAgentSkillsLock {
mut:
	mu sync.Mutex
}

const global_agent_skills_lock = &ImageAgentSkillsLock{}

fn builtin_image_agent_skills() []ImageAgentSkill {
	return [
		ImageAgentSkill{
			id:      'localized_masked_inpaint'
			title:   'Localized Masked Inpaint'
			summary: 'Build a tight selection mask before running localized diffusion edits to prevent global drift.'
			body:    '1. Inspect the canvas (with inspect_result(grid=true) if exact normalized coordinates are needed) and identify the exact edit region.\n2. Call run_selection_mask using sel.subject, sel.shape (rect|rectangle|ellipse|circle|lasso|polygon), sel.bool, or sel.wand, then refine edges with sel.modify(mode="grow"|"shrink"|"feather", params={"radius": 4}), mask.geodesic_feather, or comp.refine_mask.\n3. Confirm the mask visually from the returned thumbnail.\n4. Call run_diffusion_edit with a focused prompt describing only the desired change inside the mask; keep strength calibrated to preserve surrounding lighting and perspective.\n5. Inspect the result with inspect_result(region=..., diff_overlay=true, grid=true) to verify zero mask leakage, and clear the mask via sel.modify(mode="clear") or control_studio(action="clear_mask") before any follow-up global pass.'
			tags:    ['inpaint', 'mask', 'selection', 'diffusion']
			source:  'base'
		},
		ImageAgentSkill{
			id:      'background_swap'
			title:   'Background Swap'
			summary: 'Protect the foreground subject, invert the mask, match lighting on the new background, and clear the mask.'
			body:    '1. Select the foreground subject via run_selection_mask (sel.subject or precise sel.shape/sel.wand), then refine edges with comp.refine_mask or mask.geodesic_feather for clean hair/edge matting.\n2. Invert the selection with sel.modify(mode="invert") and apply a light feather via sel.modify(mode="feather", params={"radius": 4}) or mask.geodesic_feather for clean edge integration.\n3. Run run_diffusion_edit describing the new background, depth of field, and lighting direction consistent with the subject.\n4. Use analyze_image_region and inspect_result(diff_overlay=true) on subject vs background borders to verify color temperature, luma match, and zero subject drift.\n5. Adjust tone slightly with run_deterministic_ops if edges appear pasted, then clear the mask via sel.modify(mode="clear") or control_studio(action="clear_mask") when done.'
			tags:    ['background', 'mask', 'invert', 'composite']
			source:  'base'
		},
		ImageAgentSkill{
			id:      'cleanup_and_tone_first'
			title:   'Cleanup and Tone First'
			summary: 'Run deterministic tone, exposure, denoise, and color corrections before invoking diffusion.'
			body:    '1. Analyze overall and regional luma/RGB statistics with analyze_image_region.\n2. Prefer deterministic ops (tone.levels, tone.curves, tone.hsl, tone.white_balance, fx.blur(mode="surface"|"bilateral"), clean.median, clean.kuwahara, clean.morph, clean.freq_heal, tone.scan_cleanup(mode="luma"|"color" for color-preserving cleanup; mode="ink"|"bw"|"grayscale" for B&W line art), fx.sharpen) via run_deterministic_ops.\n3. Keep adjustments incremental and reversible across staged layers.\n4. Only escalate to run_diffusion_edit if structural content must be synthesized or removed cleanly.'
			tags:    ['tone', 'cleanup', 'deterministic', 'color']
			source:  'base'
		},
		ImageAgentSkill{
			id:      'geometry_and_alignment'
			title:   'Geometry and Alignment'
			summary: 'Fix crop, rotation, flip, and resize deterministically before localized editing or generation.'
			body:    '1. Avoid changing canvas width/height mid-edit unless explicitly requested by the user.\n2. Perform framing and geometry fixes (xform.crop, xform.layout_crop, xform.basic, xform.perspective, xform.mesh_warp) first via run_deterministic_ops so subsequent masks and ControlNet maps stay aligned.\n3. Note that dimension changes automatically clear stale selection/mask layers.\n4. Re-inspect framing, coordinates, and aspect ratio with inspect_result(grid=true) after geometry changes.'
			tags:    ['geometry', 'crop', 'rotate', 'alignment']
			source:  'base'
		},
		ImageAgentSkill{
			id:      'overlay_text_svg_last'
			title:   'Overlay Text and SVG Last'
			summary: 'Queue client-only layer stack, text, and SVG overlays after all server pixel edits complete.'
			body:    '1. Complete all server-side deterministic ops, masks, diffusion edits, and upscaling (staged checkpoints S1..Sn) first.\n2. Call run_layer_ops (stack.*, style.clear, draw.text, svg) last on client composite layers (L0..Ln) because client-only mutations are queued and subsequent server edits in the same turn still read pre-run_layer_ops pixels.\n3. Keep SVG markup strictly self-contained with inert xmlns and local fragment refs only.'
			tags:    ['text', 'svg', 'layers', 'overlay']
			source:  'base'
		},
		ImageAgentSkill{
			id:      'lora_controlnet_arch_match'
			title:   'LoRA and ControlNet Arch Match'
			summary: 'Verify active_arch from list_assets before selecting LoRAs, ControlNets, or model parameters.'
			body:    '1. Call list_assets before recommending or applying models, LoRAs, or ControlNets.\n2. Only pair LoRAs and ControlNets whose architecture matches active_arch.\n3. Omit steps/cfg_scale in run_diffusion_edit to use calibrated model defaults, especially for distilled/turbo models; pass arch-matching loras directly in run_diffusion_edit.\n4. Use run_preprocessor_preview to inspect edge/depth/pose maps. Note that control_studio(action="set_controlnet", ...) only updates the browser Studio UI controls for interactive generation and does NOT attach a ControlNet to server-side run_diffusion_edit passes.'
			tags:    ['lora', 'controlnet', 'arch', 'assets']
			source:  'base'
		},
		ImageAgentSkill{
			id:      'multi_pass_edit_decomp'
			title:   'Multi-Pass Edit Decomposition'
			summary: 'Decompose complex edit goals into ordered, independently inspected staged passes.'
			body:    '1. Break multi-part requests into discrete passes: geometry -> global tone -> localized object/region edits -> fine polish -> overlays/upscale.\n2. Execute one cohesive pass per tool call (or combine validated deterministic steps with batch(atomic=true)) so staged layers S1..Sn remain easy to compare or reject.\n3. Save named checkpoints via control_studio(action="snapshot_save", params={"name":"..."}) and list/restore with snapshot_list/snapshot_restore; call inspect_result(grid=true) after major edits to verify silhouette, lighting, proportions, and zero unrequested drift against the original reference.\n4. If a pass regresses or drifts, undo on the client via control_studio(action="undo") or restore a named snapshot via control_studio(action="snapshot_restore"), or retry cleanly from a clean layer via run_diffusion_edit(source_layer_id="base") with adjusted parameters instead of stacking edits over a degraded artifact.'
			tags:    ['workflow', 'planning', 'multi-pass', 'inspect']
			source:  'base'
		},
		ImageAgentSkill{
			id:      'final_upscale_detail'
			title:   'Final Upscale and Detail'
			summary: 'Reserve run_upscale_detail for the final pass with controlled sharpening and optional film grain.'
			body:    '1. Perform all content, tone, and localized inpaint edits at working resolution first.\n2. Call run_upscale_detail as the final pixel pass using lanczos3 or bicubic resampling.\n3. Apply gentle cas_amount or sharpen_amount to restore crisp detail without ringing halos, and optional low grain_intensity to avoid plastic smoothness.\n4. Inspect the final staged result to verify sharpness and absence of edge artifacts.'
			tags:    ['upscale', 'sharpen', 'grain', 'final']
			source:  'base'
		},
		ImageAgentSkill{
			id:      'visual_qa_and_rollback'
			title:   'Visual QA and Rollback'
			summary: 'Inspect diff metrics, native-res crops, and heatmaps after edits; undo or retry from a clean layer on regression.'
			body:    '1. After every edit, inspect the returned pixel-diff metrics: verify is_noop is false (when a visible change was expected) and changed_outside_mask_pct stays near 0 for masked edits.\n2. Call inspect_result(region=[x0,y0,x1,y1], diff_overlay=true, grid=true) to inspect native-resolution crops with canvas-space grid labels on seams, faces, hands, or text alongside the red/magenta change heatmap vs base.\n3. Use inspect_result(layer_ids=["base","S1","S2"]) for rapid side-by-side comparison across staged checkpoints.\n4. Undo/redo and named snapshots are client-side: use control_studio(action="undo"|"redo") or snapshot_save/snapshot_restore/snapshot_list to manage client history, and when retrying a regressed or drifted diffusion pass, pass run_diffusion_edit(source_layer_id="base") (or an earlier clean staged layer ID) with adjusted mask, strength, or prompt.\n5. Never stack another run_diffusion_edit pass on top of a degraded diffusion artifact; clear stale masks via control_studio(action="clear_mask") or sel.modify(mode="clear").'
			tags:    ['qa', 'inspect', 'rollback', 'history']
			source:  'base'
		},
		ImageAgentSkill{
			id:      'seamless_compositing_and_blend'
			title:   'Seamless Compositing and Blend'
			summary: 'Use edge-aware mask refinement, multi-band pyramid blend, Poisson clone, and color lock instead of hard pastes.'
			body:    '1. Build the selection mask in normalized [0..1] coordinates (sel.shape with x/y/w/h or cx/cy/rx/ry, sel.wand, sel.subject), then call comp.refine_mask (params: radius, eps, subsample) or mask.geodesic_feather for edge-aware guided mask matting (updates the active selection mask without modifying RGBA pixels).\n2. For smooth multi-band transitions across lighting and texture seams, use comp.pyramid_blend (params: levels; top-level: mask_b_b64 reference RGBA PNG) with the active selection mask.\n3. For seamless gradient-domain insertion that adapts to target illumination, use comp.gradient_clone (params: mixed_gradient, coarse_iters, fine_iters; top-level: mask_b_b64 destination RGBA PNG) with the active selection mask.\n4. To match low-frequency color/lighting from a reference image while preserving fine texture, use comp.freq_color_lock (params: levels, strength; top-level: mask_b_b64).\n5. For premultiplied linear-light alpha compositing over a background image or solid color, use comp.over_linear (top-level: mask_b_b64 or color2). All comp.* ops also accept optional dirty_x, dirty_y, dirty_w, dirty_h bounds. Clear the mask via sel.modify(mode="clear") or control_studio(action="clear_mask") when compositing is complete.'
			tags:    ['composite', 'blend', 'mask', 'poisson']
			source:  'base'
		},
		ImageAgentSkill{
			id:      'layer_stack_management'
			title:   'Layer Stack Management'
			summary: 'Manage client composite layers (L0..Ln), blend modes, masks, and overlays separately from server checkpoints (S1..Sn).'
			body:    '1. Distinguish server pixel checkpoints (S1..Sn, created by server pixel/diffusion/upscale tools and inspected via inspect_layer_stack) from client composite layers (L0..Ln, managed in the browser via run_layer_ops and client-side control_studio undo/redo).\n2. Supported run_layer_ops: stack.create (kind, name, opac, blend, ref), stack.update (target, opac, blend, vis, name), stack.delete (target), stack.reorder (target, to_index or direction="up"|"down"), stack.duplicate (target), stack.merge (target, with), stack.clip_mask (target, on), stack.mask_attach (target, source, feather, invert), stack.align (target, h, v, margin), style.clear, draw.text (text, x, y, color, font_size), and svg (svg).\n3. Standard blend modes: normal, multiply, screen, overlay, soft-light, hard-light, darken, lighten, color, and luminosity.\n4. Queue run_layer_ops after all server pixel edits finish because browser layer mutations execute after server steps.'
			tags:    ['layers', 'stack', 'blend', 'client']
			source:  'base'
		},
		ImageAgentSkill{
			id:      'object_removal_and_cleanup'
			title:   'Object Removal and Cleanup'
			summary: 'Remove unwanted objects or blemishes with tight dilated masks, seamless fill, and diff-overlay verification.'
			body:    '1. Select the unwanted object or blemish tightly via run_selection_mask (sel.shape, sel.wand, or sel.subject), then expand slightly to cover shadows/fringes with sel.modify(mode="grow", params={"radius": 4}) and soften edges with sel.modify(mode="feather", params={"radius": 3}) or mask.geodesic_feather.\n2. For small spots, blemishes, or repetitive textures, prefer deterministic retouch via run_deterministic_ops: clean.spot_heal, clean.freq_heal, clean.content_aware_fill, draw.heal, draw.clone, or comp.gradient_clone.\n3. For larger objects or complex backgrounds, call run_diffusion_edit describing only the clean background/surface that should replace the masked object.\n4. Call inspect_result(region=[x0,y0,x1,y1], diff_overlay=true, grid=true) to confirm clean removal, natural texture continuity, and zero mask leakage (changed_outside_mask_pct).\n5. If artifacts appear, undo on the client via control_studio(action="undo") and retry cleanly with run_diffusion_edit(source_layer_id="base"); once clean, clear the mask via control_studio(action="clear_mask") or sel.modify(mode="clear") so follow-up global edits are not masked.'
			tags:    ['removal', 'cleanup', 'mask', 'retouch']
			source:  'base'
		},
		ImageAgentSkill{
			id:      'sketch_to_photoreal'
			title:   'Sketch to Photorealistic Render'
			summary: 'Convert a scanned pencil/ink sketch into a photorealistic render while preserving complex anatomy and garment physics.'
			body:    '1. Check for scan artifacts (spiral notebook edge, margins, smudges) and crop cleanly via run_deterministic_ops (xform.crop), then prepare a clean structure map (tone.scan_cleanup(mode="ink") on a preview or run_preprocessor_preview(preprocessor="lineart"|"scribble")).\n2. Call list_assets to pick the best installed photorealistic model, compatible sketch/anime-to-photo LoRAs, and a matching Lineart/Scribble ControlNet for the active architecture.\n3. Run run_diffusion_edit with the arch-matching Lineart/Scribble unit in controlnets (weight: 0.75..0.85, guidance_end: 0.65..0.75 so photorealistic skin, feathers, hair, and fabric replace pencil lines in the final steps) and faithfully preserve every anatomical and garment-physics detail from the user description.\n4. Visually inspect with inspect_result(grid=true) against the original sketch; fix any drifted anatomical or garment junctions (e.g. hands, wing/limb attachments, collar/strap physics, face/ears) via localized run_selection_mask (sel.shape + mask.geodesic_feather) + run_diffusion_edit(inpaint_full_res: true, strength: 0.45..0.55) rather than re-rolling the whole frame, then clear the mask via sel.modify(mode="clear") or control_studio(action="clear_mask").'
			tags:    ['sketch', 'drawing', 'pencil', 'lineart', 'photoreal', 'photorealistic',
				'scan', 'render', 'fantasy', 'creature']
			source:  'base'
		},
	]
}

fn is_base_agent_skill_id(id string) bool {
	clean := id.trim_space().to_lower()
	for sk in builtin_image_agent_skills() {
		if sk.id == clean {
			return true
		}
	}
	return false
}

fn validate_agent_skill_id(id string) bool {
	if id.len == 0 || id.len > 64 {
		return false
	}
	b0 := id[0]
	if !((b0 >= `a` && b0 <= `z`) || (b0 >= `0` && b0 <= `9`)) {
		return false
	}
	for i := 1; i < id.len; i++ {
		b := id[i]
		if !((b >= `a` && b <= `z`) || (b >= `0` && b <= `9`) || b == `_` || b == `-`) {
			return false
		}
	}
	return true
}

fn truncate_utf8_safe(raw string, max_chars int) string {
	tr := raw.trim_space()
	if tr.len == 0 || max_chars <= 0 {
		return ''
	}
	if tr.len <= max_chars {
		return tr
	}
	mut end := max_chars
	for end > 0 && (tr[end] & 0xc0) == 0x80 {
		end--
	}
	return tr[..end].trim_space()
}

fn sanitize_skill_tags(raw_tags []string) []string {
	mut out := []string{}
	for raw in raw_tags {
		if out.len >= image_agent_max_skill_tags {
			break
		}
		clean := truncate_utf8_safe(raw.to_lower(), image_agent_max_skill_tag_chars)
		if clean.len == 0 || clean in out {
			continue
		}
		out << clean
	}
	return out
}

fn validate_and_normalize_skill(sk ImageAgentSkill, forced_source string) !ImageAgentSkill {
	id := sk.id.trim_space().to_lower()
	if !validate_agent_skill_id(id) {
		return error('invalid skill id: must match ^[a-z0-9][a-z0-9_-]{0,63}$')
	}
	title := sk.title.trim_space()
	if title.len == 0 {
		return error('skill title is required')
	}
	if title.len > image_agent_max_skill_title_chars {
		return error('skill title exceeds ${image_agent_max_skill_title_chars} characters')
	}
	summary := sk.summary.trim_space()
	if summary.len > image_agent_max_skill_summary_chars {
		return error('skill summary exceeds ${image_agent_max_skill_summary_chars} characters')
	}
	body := sk.body.trim_space()
	if body.len == 0 {
		return error('skill body is required')
	}
	if body.len > image_agent_max_skill_body_chars {
		return error('skill body exceeds ${image_agent_max_skill_body_chars} characters')
	}
	if sk.tags.len > image_agent_max_skill_tags {
		return error('skill tags exceed maximum of ${image_agent_max_skill_tags}')
	}
	tags := sanitize_skill_tags(sk.tags)
	src := if forced_source.len > 0 { forced_source } else { sk.source.trim_space().to_lower() }
	if src !in ['base', 'server', 'session'] {
		return error('invalid skill source')
	}
	return ImageAgentSkill{
		id:      id
		title:   title
		summary: summary
		body:    body
		tags:    tags
		source:  src
	}
}

fn agent_skills_store_path() string {
	env_path := os.getenv('ES_AGENT_SKILLS_PATH').trim_space()
	if env_path.len > 0 {
		return env_path
	}
	return os.join_path(os.home_dir(), '.config', 'engine-synthesis', 'agent_skills.json')
}

fn image_agent_skill_to_json(sk ImageAgentSkill) string {
	mut tag_items := []string{cap: sk.tags.len}
	for t in sk.tags {
		tag_items << jstr(t)
	}
	return '{"id":${jstr(sk.id)},"title":${jstr(sk.title)},"summary":${jstr(sk.summary)},"body":${jstr(sk.body)},"tags":[${tag_items.join(',')}],"source":${jstr(sk.source)}}'
}

fn image_agent_skill_summary_json(sk ImageAgentSkill) string {
	mut tag_items := []string{cap: sk.tags.len}
	for t in sk.tags {
		tag_items << jstr(t)
	}
	return '{"id":${jstr(sk.id)},"title":${jstr(sk.title)},"summary":${jstr(sk.summary)},"tags":[${tag_items.join(',')}],"source":${jstr(sk.source)}}'
}

fn image_agent_skills_list_to_json(skills []ImageAgentSkill) string {
	mut items := []string{cap: skills.len}
	for sk in skills {
		items << image_agent_skill_to_json(sk)
	}
	return '[${items.join(',')}]'
}

fn parse_agent_skill_map(m map[string]json2.Any, forced_source string) !ImageAgentSkill {
	id := if v := m['id'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	title := if v := m['title'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	summary := if v := m['summary'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	body := if v := m['body'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}
	mut tags := []string{}
	if tv := m['tags'] {
		if tv is []json2.Any {
			arr := tv.as_array()
			if arr.len > image_agent_max_skill_tags {
				return error('skill tags exceed maximum of ${image_agent_max_skill_tags}')
			}
			for item in arr {
				if item !is json2.Null {
					tags << item.str()
				}
			}
		} else if tv is string {
			for part in tv.str().split(',') {
				p := part.trim_space()
				if p.len > 0 {
					tags << p
				}
			}
		}
	}
	return validate_and_normalize_skill(ImageAgentSkill{
		id:      id
		title:   title
		summary: summary
		body:    body
		tags:    tags
		source:  forced_source
	}, forced_source)
}

fn parse_skills_json_array(raw string, forced_source string) []ImageAgentSkill {
	trimmed := raw.trim_space()
	if trimmed.len == 0 || trimmed.len > image_agent_max_skills_file_bytes {
		return []ImageAgentSkill{}
	}
	dec := json2.decode[json2.Any](trimmed) or { return []ImageAgentSkill{} }
	mut arr := []json2.Any{}
	if dec is []json2.Any {
		arr = dec.as_array()
	} else if dec is map[string]json2.Any {
		if sv := dec.as_map()['skills'] {
			if sv is []json2.Any {
				arr = sv.as_array()
			}
		}
	}
	mut out := []ImageAgentSkill{}
	mut seen := map[string]int{}
	for item in arr {
		if item !is map[string]json2.Any {
			continue
		}
		sk := parse_agent_skill_map(item.as_map(), forced_source) or { continue }
		if is_base_agent_skill_id(sk.id) {
			continue
		}
		if idx := seen[sk.id] {
			out[idx] = sk
			continue
		}
		if out.len >= image_agent_max_custom_skills {
			break
		}
		seen[sk.id] = out.len
		out << sk
	}
	return out
}

fn parse_client_skills_json(raw string) []ImageAgentSkill {
	return parse_skills_json_array(raw, 'session')
}

fn load_server_agent_skills_unlocked() []ImageAgentSkill {
	path := agent_skills_store_path()
	if !os.is_file(path) {
		return []ImageAgentSkill{}
	}
	if os.file_size(path) > image_agent_max_skills_file_bytes {
		return []ImageAgentSkill{}
	}
	raw := os.read_file(path) or { return []ImageAgentSkill{} }
	return parse_skills_json_array(raw, 'server')
}

fn load_server_agent_skills() []ImageAgentSkill {
	mut lk := unsafe { global_agent_skills_lock }
	lk.mu.@lock()
	defer {
		lk.mu.unlock()
	}
	return load_server_agent_skills_unlocked()
}

fn write_server_agent_skills_atomic_unlocked(skills []ImageAgentSkill) ! {
	path := agent_skills_store_path()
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
	if C.fsync(f.fd) != 0 {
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

fn save_server_agent_skill(sk ImageAgentSkill) ! {
	norm := validate_and_normalize_skill(sk, 'server')!
	if is_base_agent_skill_id(norm.id) {
		return error('cannot overwrite read-only base skill "${norm.id}"')
	}
	mut lk := unsafe { global_agent_skills_lock }
	lk.mu.@lock()
	defer {
		lk.mu.unlock()
	}
	mut existing := load_server_agent_skills_unlocked()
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
	write_server_agent_skills_atomic_unlocked(existing)!
}

fn delete_server_agent_skill(id string) ! {
	clean := id.trim_space().to_lower()
	if !validate_agent_skill_id(clean) {
		return error('invalid skill id: must match ^[a-z0-9][a-z0-9_-]{0,63}$')
	}
	if is_base_agent_skill_id(clean) {
		return error('cannot delete read-only base skill "${clean}"')
	}
	mut lk := unsafe { global_agent_skills_lock }
	lk.mu.@lock()
	defer {
		lk.mu.unlock()
	}
	mut existing := load_server_agent_skills_unlocked()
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
	write_server_agent_skills_atomic_unlocked(next)!
}

fn merge_agent_skills(client_skills []ImageAgentSkill) []ImageAgentSkill {
	mut out := builtin_image_agent_skills()
	mut base_ids := map[string]bool{}
	for sk in out {
		base_ids[sk.id] = true
	}
	mut idx_by_id := map[string]int{}
	for sk in load_server_agent_skills() {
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

fn agent_skills_prompt_summary(client_skills_json string) string {
	client := parse_client_skills_json(client_skills_json)
	all := merge_agent_skills(client)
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

fn handle_image_agent_skills_list(req http.Request) http.Response {
	if req.method != .get {
		return image_err_resp(.method_not_allowed, 'GET required on /v1/image/agent/skills',
			'method_not_allowed')
	}
	skills := merge_agent_skills([]ImageAgentSkill{})
	return image_json_resp(.ok, '{"ok":true,"skills":${image_agent_skills_list_to_json(skills)}}')
}

fn handle_image_agent_skills_save(req http.Request) http.Response {
	if req.method != .post {
		return image_err_resp(.method_not_allowed, 'POST required on /v1/image/agent/skills',
			'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	sk := parse_agent_skill_map(m, 'server') or {
		return image_err_resp(.bad_request, err.msg(), 'invalid_skill')
	}
	if is_base_agent_skill_id(sk.id) {
		return image_err_resp(.bad_request, 'cannot overwrite read-only base skill "${sk.id}"',
			'readonly_base_skill')
	}
	save_server_agent_skill(sk) or {
		msg := err.msg()
		if msg.contains('limit reached') {
			return image_err_resp(.bad_request, msg, 'skills_limit_reached')
		}
		if msg.contains('read-only base') {
			return image_err_resp(.bad_request, msg, 'readonly_base_skill')
		}
		return image_err_resp(.internal_server_error, 'failed to persist skill', 'skill_save_failed')
	}
	return image_json_resp(.ok, '{"ok":true,"skill":${image_agent_skill_to_json(sk)}}')
}

fn handle_image_agent_skills_delete(req http.Request, id string) http.Response {
	if req.method != .delete {
		return image_err_resp(.method_not_allowed, 'DELETE required on /v1/image/agent/skills/{id}',
			'method_not_allowed')
	}
	clean := id.trim_space().to_lower()
	if !validate_agent_skill_id(clean) {
		return image_err_resp(.bad_request, 'invalid skill id: must match ^[a-z0-9][a-z0-9_-]{0,63}$',
			'invalid_skill_id')
	}
	if is_base_agent_skill_id(clean) {
		return image_err_resp(.bad_request, 'cannot delete read-only base skill "${clean}"',
			'readonly_base_skill')
	}
	delete_server_agent_skill(clean) or {
		msg := err.msg()
		if msg.contains('not found') {
			return image_err_resp(.not_found, msg, 'skill_not_found')
		}
		if msg.contains('read-only base') {
			return image_err_resp(.bad_request, msg, 'readonly_base_skill')
		}
		return image_err_resp(.internal_server_error, 'failed to delete skill', 'skill_delete_failed')
	}
	return image_json_resp(.ok, '{"ok":true,"deleted":true,"id":${jstr(clean)}}')
}

fn exec_agent_skill_tool(mut s ImageAgentSession, tool_name string, args_map map[string]json2.Any) ImageAgentToolOutcome {
	match tool_name {
		'list_skills' {
			s.mu.@lock()
			client_raw := s.client_skills_json
			s.mu.unlock()
			all := merge_agent_skills(parse_client_skills_json(client_raw))
			filter_tag := json_opt_str(args_map, 'tag', '').trim_space().to_lower()
			filter_src := json_opt_str(args_map, 'source', '').trim_space().to_lower()
			if filter_src.len > 0 && filter_src !in ['base', 'server', 'session'] {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_skill_source'
					result_json: '{"ok":false,"error_code":"invalid_skill_source","source":${jstr(filter_src)}}'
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
					result_json: '{"ok":false,"error_code":"invalid_skill_id","id":${jstr(id)}}'
					summary:     'Invalid skill id'
				}
			}
			s.mu.@lock()
			client_raw := s.client_skills_json
			s.mu.unlock()
			all := merge_agent_skills(parse_client_skills_json(client_raw))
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
				avail << jstr(sk.id)
			}
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'skill_not_found'
				result_json: '{"ok":false,"error_code":"skill_not_found","id":${jstr(id)},"available_ids":[${avail.join(',')}]}'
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
					result_json: '{"ok":false,"error_code":"invalid_skill_scope","scope":${jstr(scope)}}'
					summary:     'Invalid skill scope (expected session or server)'
				}
			}
			sk := parse_agent_skill_map(args_map, scope) or {
				detail := sanitize_agent_error_detail(err.msg(), 'invalid skill')
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_skill'
					result_json: '{"ok":false,"error_code":"invalid_skill","reason":${jstr(detail)}}'
					summary:     'Invalid skill: ${detail}'
				}
			}
			if is_base_agent_skill_id(sk.id) {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'readonly_base_skill'
					result_json: '{"ok":false,"error_code":"readonly_base_skill","id":${jstr(sk.id)}}'
					summary:     'Cannot overwrite read-only base skill ${sk.id}'
				}
			}
			if scope == 'server' {
				save_server_agent_skill(sk) or {
					detail := sanitize_agent_error_detail(err.msg(), 'skill save failed')
					return ImageAgentToolOutcome{
						ok:          false
						error_code:  'skill_save_failed'
						result_json: '{"ok":false,"error_code":"skill_save_failed","reason":${jstr(detail)}}'
						summary:     'Failed to save server skill ${sk.id}: ${detail}'
					}
				}
				return ImageAgentToolOutcome{
					ok:          true
					result_json: '{"ok":true,"scope":"server","skill":${image_agent_skill_to_json(sk)}}'
					summary:     'Saved server skill ${sk.id}'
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
					result_json: '{"ok":false,"error_code":"invalid_skill_id","id":${jstr(id)}}'
					summary:     'Invalid skill id'
				}
			}
			if is_base_agent_skill_id(id) {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'readonly_base_skill'
					result_json: '{"ok":false,"error_code":"readonly_base_skill","id":${jstr(id)}}'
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
					result_json: '{"ok":false,"error_code":"invalid_skill_scope","scope":${jstr(scope)}}'
					summary:     'Invalid skill scope (expected session or server)'
				}
			}
			if scope == 'server' {
				delete_server_agent_skill(id) or {
					msg := err.msg()
					code := if msg.contains('not found') {
						'skill_not_found'
					} else {
						'skill_delete_failed'
					}
					detail := sanitize_agent_error_detail(msg, code)
					return ImageAgentToolOutcome{
						ok:          false
						error_code:  code
						result_json: '{"ok":false,"error_code":${jstr(code)},"id":${jstr(id)},"reason":${jstr(detail)}}'
						summary:     'Failed to delete server skill ${id}: ${detail}'
					}
				}
				return ImageAgentToolOutcome{
					ok:          true
					result_json: '{"ok":true,"scope":"server","deleted":true,"id":${jstr(id)}}'
					summary:     'Deleted server skill ${id}'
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
					result_json: '{"ok":false,"error_code":"skill_not_found","scope":"session","id":${jstr(id)}}'
					summary:     'Session skill not found: ${id}'
				}
			}
			ui_payload := '{"action":"delete_skill","params":{"id":${jstr(id)}}}'
			return ImageAgentToolOutcome{
				ok:             true
				ui_action_json: ui_payload
				result_json:    '{"ok":true,"scope":"session","deleted":true,"id":${jstr(id)},"emitted":true}'
				summary:        'Deleted session skill ${id}'
			}
		}
		else {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'unknown_tool'
				result_json: '{"ok":false,"error_code":"unknown_tool","tool":${jstr(tool_name)}}'
				summary:     'Unknown skill tool'
			}
		}
	}
}
