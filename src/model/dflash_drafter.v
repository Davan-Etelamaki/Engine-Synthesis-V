module model

import cognition
import contracts
import cuda
import draft
import json2
import loader
import os
import sync
import time

@[heap]
struct CjkHeadBlockCache {
pub mut:
	mu    sync.Mutex
	ready bool
	blk   cognition.CjkHeadBlock
}

const model_cjk_head_block_cache = &CjkHeadBlockCache{}

pub fn set_cjk_head_block_vocab(vocab_strs []string) {
	mut c := unsafe { model_cjk_head_block_cache }
	c.mu.@lock()
	defer { c.mu.unlock() }
	if vocab_strs.len == 0 {
		c.ready = false
		c.blk = cognition.CjkHeadBlock{}
		return
	}
	c.blk = cognition.build_cjk_head_block(vocab_strs, cognition.CjkHeadBlockConfig{
		enabled: true
	})
	c.ready = true
}

pub fn apply_cached_cjk_head_block(mut logits []f32) bool {
	mut c := unsafe { model_cjk_head_block_cache }
	c.mu.@lock()
	if !c.ready || c.blk.blocked_count == 0 {
		c.mu.unlock()
		return false
	}
	blk := c.blk
	c.mu.unlock()
	return blk.apply_cjk_mask(mut logits, '')
}

pub const dflash_max_batch = 8
pub const dflash_min_tap_cap_rows = 512
pub const dflash_chain_block2_thresh = f32(0.75)
pub const dflash_tree_buckets = [3, 5, 7, 11, 15]
pub const dflash_tree_row_cost = f32(0.025)

pub fn dflash_effective_tap_cap(tap_cap_rows int) int {
	return if tap_cap_rows >= dflash_min_tap_cap_rows {
		tap_cap_rows
	} else {
		dflash_min_tap_cap_rows
	}
}

pub fn dflash_should_chain_block2(b1_probs []f32, min_joint_prob f32) bool {
	if b1_probs.len == 0 {
		return false
	}
	mut joint := f32(1.0)
	for p in b1_probs {
		if p <= 0.0 {
			return false
		}
		joint *= p
	}
	return joint >= min_joint_prob
}

pub struct DFlashConfig {
pub:
	active                bool
	kind                  string
	num_hidden_layers     int = 5
	hidden_size           int = 2048
	intermediate_size     int = 6144
	num_attention_heads   int = 16
	num_key_value_heads   int = 4
	head_dim              int = 128
	sliding_window        int = 2048
	rope_theta            f32 = 10000.0
	rms_norm_eps          f32 = 1e-6
	block_size            int = 8
	conv_group_size       int = 16
	conv_kernel_size      int = 2
	mask_token_id         int = 248077
	selector_rank         int = 256
	selector_top_k        int = 16
	vocab_size            int = 248320
	target_layer_ids      []int
	host_pinned_codebooks bool
}

pub struct DFlashLayerWeights {
pub mut:
	input_layernorm_w          voidptr
	post_attention_layernorm_w voidptr
	q_proj_w                   voidptr
	k_proj_w                   voidptr
	v_proj_w                   voidptr
	o_proj_w                   voidptr
	q_norm_w                   voidptr
	k_norm_w                   voidptr
	attn_conv_base_w           voidptr
	attn_conv_proj_w           voidptr
	mlp_conv_base_w            voidptr
	mlp_conv_proj_w            voidptr
	gate_proj_w                voidptr
	up_proj_w                  voidptr
	down_proj_w                voidptr
}

pub struct DFlashChainResult {
pub:
	tokens [][]u32
	probs  [][]f32
	sum_sq [][]f32
}

pub struct DFlashTreeResult {
pub:
	tokens  []u32
	parents []i32
	scores  []f32
	bucket  int
}

pub struct DFlashDrafter {
pub mut:
	cfg               DFlashConfig
	manifest          loader.ModelManifest
	active            bool
	loaded            bool
	gpu_ready         bool
	prob_deciles      draft.ProbDeciles = draft.new_prob_deciles()
	weight_ptrs       map[string]voidptr
	pinned_ptrs       map[string]voidptr
	target_layer_slot map[int]int
	layers            []DFlashLayerWeights
	fc_w              voidptr
	hidden_norm_w     voidptr
	norm_w            voidptr
	sel_proj_w        voidptr
	sel_pred_cb       voidptr
	sel_succ_cb       voidptr
	embed_w           voidptr
	// Per-slot circular sliding KV ring ([num_layers] of [ring_slots, ring_cap, num_kv_heads, head_dim] BF16)
	k_ring         []voidptr
	v_ring         []voidptr
	ring_slots     int
	ring_cap       int
	slot_valid_len []int
	slot_ring_end  []int
	// Reusable device scratch buffers
	scratch_ready  bool
	scratch_bsz    int
	tap_cap_rows   int
	tap_buf        voidptr
	ctx_proj_buf   voidptr
	x_buf          voidptr
	x_norm_buf     voidptr
	x_norm_f16_buf voidptr
	conv_dyn_buf   voidptr
	conv_out_buf   voidptr
	q_buf          voidptr
	k_buf          voidptr
	v_buf          voidptr
	attn_out_buf   voidptr
	mlp_gate_buf   voidptr
	mlp_up_buf     voidptr
	mlp_out_buf    voidptr
	logits_f16_buf voidptr
	logits_f32_buf &f32 = unsafe { nil }
	sel_hidden_buf voidptr
	d_root_tokens  &i32 = unsafe { nil }
	d_slot_ids     &i32 = unsafe { nil }
	d_ctx_lens     &i32 = unsafe { nil }
	d_base_pos     &i32 = unsafe { nil }
	d_ring_pos     &i32 = unsafe { nil }
	d_out_tokens   &i32 = unsafe { nil }
	d_out_probs    &f32 = unsafe { nil }
	d_out_sum_sq   &f32 = unsafe { nil }
	h_out_tokens   &i32 = unsafe { nil }
	h_out_probs    &f32 = unsafe { nil }
	h_out_sum_sq   &f32 = unsafe { nil }
	d_tree_tokens  &i32 = unsafe { nil }
	d_tree_parents &i32 = unsafe { nil }
	d_tree_scores  &f32 = unsafe { nil }
	d_tree_count   &int = unsafe { nil }
	d_sel_scratch          voidptr
	draft_short_vocab      int
	draft_vocab_map        &i32 = unsafe { nil }
	h_draft_vocab_map      []i32
	graph_bsz1             cuda.Graph     = unsafe { nil }
	graph_exec_bsz1        cuda.GraphExec = unsafe { nil }
	graph_bsz1_ready       bool
	graph_bsz1_warmed      bool
	graph_bsz1_failed      bool
	graph_bsz1_short_vocab int
	graph_tree             cuda.Graph     = unsafe { nil }
	graph_exec_tree        cuda.GraphExec = unsafe { nil }
	graph_tree_ready       bool
	graph_tree_warmed      bool
	graph_tree_failed      bool
	graph_tree_short_vocab int
	confidence_thresh f32 = 0.05
	total_drafts        u64
	total_block2_chains u64
	trimmed_tokens      u64
	ctx_kv_appends    u64
	last_draft_us     f64
	total_draft_us    f64
}

fn json_int_fallback(sub map[string]json2.Any, root map[string]json2.Any, key string, def int) int {
	if key in sub {
		v := (sub[key] or { json2.Any(def) }).int()
		return if v > 0 { v } else { def }
	}
	if key in root {
		v := (root[key] or { json2.Any(def) }).int()
		return if v > 0 { v } else { def }
	}
	return def
}

fn json_f32_fallback(sub map[string]json2.Any, root map[string]json2.Any, key string, def f32) f32 {
	if key in sub {
		v := (sub[key] or { json2.Any(def) }).f32()
		return if v > 0.0 { v } else { def }
	}
	if key in root {
		v := (root[key] or { json2.Any(def) }).f32()
		return if v > 0.0 { v } else { def }
	}
	return def
}

fn json_nested_f32(m map[string]json2.Any, parent_key string, child_key string) f32 {
	if parent_key in m {
		nested := (m[parent_key] or { return f32(0.0) }).as_map()
		if child_key in nested {
			v := (nested[child_key] or { json2.Any(f32(0.0)) }).f32()
			if v > 0.0 {
				return v
			}
		}
	}
	return f32(0.0)
}

fn json_rope_theta_fallback(sub map[string]json2.Any, root map[string]json2.Any, def f32) f32 {
	if 'rope_theta' in sub {
		v := (sub['rope_theta'] or { json2.Any(def) }).f32()
		if v > 0.0 {
			return v
		}
	}
	if 'rope_theta' in root {
		v := (root['rope_theta'] or { json2.Any(def) }).f32()
		if v > 0.0 {
			return v
		}
	}
	for pk in ['rope_parameters', 'rope_scaling'] {
		v_sub := json_nested_f32(sub, pk, 'rope_theta')
		if v_sub > 0.0 {
			return v_sub
		}
		v_root := json_nested_f32(root, pk, 'rope_theta')
		if v_root > 0.0 {
			return v_root
		}
	}
	return def
}

pub fn dflash_conv_dyn_dim(hidden_size int, conv_group_size int, conv_kernel_size int) int {
	if hidden_size <= 0 || conv_kernel_size <= 0 {
		return 0
	}
	g_sz := if conv_group_size > 0 { conv_group_size } else { 16 }
	groups := hidden_size / g_sz
	return 2 * groups * conv_kernel_size
}

pub fn dflash_prefill_ring_window(start_pos int, rows int, cap int) (int, int, int) {
	if rows <= 0 {
		return 0, 0, start_pos
	}
	if cap > 0 && rows > cap {
		skip := rows - cap
		return cap, skip, start_pos + skip
	}
	return rows, 0, start_pos
}

pub fn parse_dflash_config_json(txt string, host_pinned_codebooks bool) !DFlashConfig {
	root := json2.decode[json2.Any](txt)!.as_map()
	sub := if 'dflash_config' in root {
		root['dflash_config'] or { json2.Any(root) }.as_map()
	} else {
		root
	}
	model_type := (root['model_type'] or { json2.Any('') }).str().to_lower()
	drafter_type := (sub['drafter_type'] or { json2.Any('') }).str().to_lower()
	archs := (root['architectures'] or { json2.Any([]json2.Any{}) }).as_array()
	mut arch_lower := ''
	if archs.len > 0 {
		arch_lower = archs[0].str().to_lower()
	}
	has_hfd := 'hfd' in root || 'hfd_metadata' in root || 'hfd' in sub
	kind := if has_hfd || model_type.contains('dfly') || drafter_type.contains('dfly')
		|| arch_lower.contains('dfly') {
		'dfly2'
	} else {
		'dflash2'
	}
	hidden_size := json_int_fallback(sub, root, 'hidden_size', 2048)
	num_heads := json_int_fallback(sub, root, 'num_attention_heads', 16)
	num_kv_heads := json_int_fallback(sub, root, 'num_key_value_heads', 4)
	default_hd := if num_heads > 0 && hidden_size >= num_heads { hidden_size / num_heads } else { 128 }
	head_dim := json_int_fallback(sub, root, 'head_dim', default_hd)
	inter_default := hidden_size * 3
	inter_size := json_int_fallback(sub, root, 'intermediate_size', inter_default)
	mut target_ids := []int{}
	raw_ids := if 'target_layer_ids' in sub {
		(sub['target_layer_ids'] or { json2.Any([]json2.Any{}) }).as_array()
	} else {
		(root['target_layer_ids'] or { json2.Any([]json2.Any{}) }).as_array()
	}
	for id_any in raw_ids {
		target_ids << id_any.int()
	}
	return DFlashConfig{
		active:                true
		kind:                  kind
		num_hidden_layers:     json_int_fallback(sub, root, 'num_hidden_layers', 5)
		hidden_size:           hidden_size
		intermediate_size:     inter_size
		num_attention_heads:   num_heads
		num_key_value_heads:   num_kv_heads
		head_dim:              head_dim
		sliding_window:        json_int_fallback(sub, root, 'sliding_window', 2048)
		rope_theta:            json_rope_theta_fallback(sub, root, f32(10000.0))
		rms_norm_eps:          json_f32_fallback(sub, root, 'rms_norm_eps', f32(1e-6))
		block_size:            json_int_fallback(sub, root, 'block_size', 8)
		conv_group_size:       json_int_fallback(sub, root, 'conv_group_size', 16)
		conv_kernel_size:      json_int_fallback(sub, root, 'conv_kernel_size', 2)
		mask_token_id:         json_int_fallback(sub, root, 'mask_token_id', 248077)
		selector_rank:         json_int_fallback(sub, root, 'selector_rank', 256)
		selector_top_k:        json_int_fallback(sub, root, 'selector_top_k', 16)
		vocab_size:            json_int_fallback(sub, root, 'vocab_size', 248320)
		target_layer_ids:      target_ids
		host_pinned_codebooks: host_pinned_codebooks
	}
}

pub fn load_dflash_drafter(dir string, host_pinned_codebooks bool) !DFlashDrafter {
	trimmed := dir.trim_space()
	if trimmed.len == 0 {
		return DFlashDrafter{}
	}
	cfg_path := os.join_path(trimmed, 'config.json')
	txt := os.read_file(cfg_path) or {
		return error('load_dflash_drafter: failed to read ${cfg_path}: ${err}')
	}
	mut cfg := parse_dflash_config_json(txt, host_pinned_codebooks)!
	if cfg.kind != 'dfly2' {
		entries := os.ls(trimmed) or { []string{} }
		for entry in entries {
			if entry.to_lower().ends_with('.hfd') {
				cfg = DFlashConfig{
					...cfg
					kind: 'dfly2'
				}
				break
			}
		}
	}
	manifest := loader.load_model_manifest(trimmed)!
	mut tap_map := map[int]int{}
	for idx, lid in cfg.target_layer_ids {
		tap_map[lid] = idx
	}
	return DFlashDrafter{
		cfg:               cfg
		manifest:          manifest
		active:            true
		loaded:            true
		weight_ptrs:       map[string]voidptr{}
		pinned_ptrs:       map[string]voidptr{}
		target_layer_slot: tap_map
		confidence_thresh: 0.05
	}
}

fn (d &DFlashDrafter) lookup_weight(names []string) voidptr {
	for n in names {
		if p := d.weight_ptrs[n] {
			if p != unsafe { nil } {
				return p
			}
		}
		if p := d.pinned_ptrs[n] {
			if p != unsafe { nil } {
				return p
			}
		}
	}
	return unsafe { nil }
}

fn is_selector_codebook_tensor(name string) bool {
	return name.starts_with('candidate_selector.') && (name.contains('pred') || name.contains('succ') || name.contains('codebook'))
}

pub fn (mut d DFlashDrafter) load_gpu_weights(dry_run bool) ! {
	if !d.loaded || !d.active || d.gpu_ready || dry_run || !cuda.is_cuda_enabled() {
		return
	}
	for name, loc in d.manifest.tensor_index {
		if loc.meta.length == 0 {
			continue
		}
		raw := loader.read_tensor_loc_bytes(loc) or {
			d.close()
			return error('dflash load_gpu_weights: failed reading ${name}: ${err}')
		}
		if d.cfg.host_pinned_codebooks && is_selector_codebook_tensor(name) {
			hp := cuda.malloc_host_pinned(u64(raw.len)) or {
				d.close()
				return error('dflash load_gpu_weights: host_pinned alloc failed for ${name}: ${err}')
			}
			unsafe { C.memcpy(hp, raw.data, uint(raw.len)) }
			d.pinned_ptrs[name] = hp
			continue
		}
		dev := cuda.malloc_device(u64(raw.len)) or {
			d.close()
			return error('dflash load_gpu_weights: malloc failed for ${name}: ${err}')
		}
		rc := cuda.memcpy_sync(dev, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device)
		if rc != 0 {
			cuda.free_device(dev)
			d.close()
			return error('dflash load_gpu_weights: H2D copy failed for ${name}: rc=${rc}')
		}
		d.weight_ptrs[name] = dev
	}
	d.bind_layer_weights()
	d.validate_manifest_bindings() or {
		d.close()
		return err
	}
	d.gpu_ready = true
}

fn check_manifest_req(index map[string]loader.TensorLoc, label string, names []string, mut matched map[string]bool, mut missing []string) {
	for n in names {
		if n in index {
			matched[n] = true
			return
		}
	}
	missing << label
}

pub fn (d &DFlashDrafter) validate_manifest_bindings() ! {
	mut matched := map[string]bool{}
	mut missing := []string{}
	idx := d.manifest.tensor_index
	check_manifest_req(idx, 'fc', ['fc.weight', 'model.fc.weight'], mut matched, mut missing)
	check_manifest_req(idx, 'hidden_norm', ['hidden_norm.weight', 'model.hidden_norm.weight'], mut matched, mut missing)
	check_manifest_req(idx, 'norm', ['norm.weight', 'model.norm.weight'], mut matched, mut missing)
	check_manifest_req(idx, 'sel_proj', ['candidate_selector.hidden_projection.weight', 'candidate_selector.proj.weight',
		'candidate_selector.hidden_proj.weight'], mut matched, mut missing)
	check_manifest_req(idx, 'sel_pred_cb', ['candidate_selector.predecessor_codebook', 'candidate_selector.pred_codebook.weight',
		'candidate_selector.pred_codebook'], mut matched, mut missing)
	check_manifest_req(idx, 'sel_succ_cb', ['candidate_selector.successor_codebook', 'candidate_selector.succ_codebook.weight',
		'candidate_selector.succ_codebook'], mut matched, mut missing)
	for opt_name in ['embed_tokens.weight', 'model.embed_tokens.weight'] {
		if opt_name in idx {
			matched[opt_name] = true
		}
	}
	n_layers := if d.cfg.num_hidden_layers > 0 { d.cfg.num_hidden_layers } else { 5 }
	for li in 0 .. n_layers {
		p0 := 'layers.${li}'
		p1 := 'model.layers.${li}'
		check_manifest_req(idx, '${p0}.input_layernorm', ['${p0}.input_layernorm.weight', '${p1}.input_layernorm.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.post_attention_layernorm', ['${p0}.post_attention_layernorm.weight',
			'${p1}.post_attention_layernorm.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.self_attn.q_proj', ['${p0}.self_attn.q_proj.weight', '${p1}.self_attn.q_proj.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.self_attn.k_proj', ['${p0}.self_attn.k_proj.weight', '${p1}.self_attn.k_proj.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.self_attn.v_proj', ['${p0}.self_attn.v_proj.weight', '${p1}.self_attn.v_proj.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.self_attn.o_proj', ['${p0}.self_attn.o_proj.weight', '${p1}.self_attn.o_proj.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.self_attn.q_norm', ['${p0}.self_attn.q_norm.weight', '${p1}.self_attn.q_norm.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.self_attn.k_norm', ['${p0}.self_attn.k_norm.weight', '${p1}.self_attn.k_norm.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.attention_conv.base_kernel', ['${p0}.attention_conv.base_kernel',
			'${p1}.attention_conv.base_kernel'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.attention_conv.kernel_projection', ['${p0}.attention_conv.kernel_projection.weight',
			'${p1}.attention_conv.kernel_projection.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.mlp_conv.base_kernel', ['${p0}.mlp_conv.base_kernel',
			'${p1}.mlp_conv.base_kernel'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.mlp_conv.kernel_projection', ['${p0}.mlp_conv.kernel_projection.weight',
			'${p1}.mlp_conv.kernel_projection.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.mlp.gate_proj', ['${p0}.mlp.gate_proj.weight', '${p1}.mlp.gate_proj.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.mlp.up_proj', ['${p0}.mlp.up_proj.weight', '${p1}.mlp.up_proj.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.mlp.down_proj', ['${p0}.mlp.down_proj.weight', '${p1}.mlp.down_proj.weight'], mut matched, mut missing)
	}
	if missing.len > 0 {
		return error('dflash validate_manifest_bindings: missing required tensors: ${missing.join(", ")}')
	}
	mut unbound := []string{}
	for name, _ in d.manifest.tensor_index {
		if name !in matched {
			unbound << name
		}
	}
	if unbound.len > 0 {
		unbound.sort()
		return error('dflash validate_manifest_bindings: unbound/unknown tensors: ${unbound.join(", ")}')
	}
}

fn (mut d DFlashDrafter) bind_layer_weights() {
	d.fc_w = d.lookup_weight(['fc.weight', 'model.fc.weight'])
	d.hidden_norm_w = d.lookup_weight(['hidden_norm.weight', 'model.hidden_norm.weight'])
	d.norm_w = d.lookup_weight(['norm.weight', 'model.norm.weight'])
	d.embed_w = d.lookup_weight(['embed_tokens.weight', 'model.embed_tokens.weight'])
	d.sel_proj_w = d.lookup_weight(['candidate_selector.hidden_projection.weight',
		'candidate_selector.proj.weight', 'candidate_selector.hidden_proj.weight'])
	d.sel_pred_cb = d.lookup_weight(['candidate_selector.predecessor_codebook',
		'candidate_selector.pred_codebook.weight', 'candidate_selector.pred_codebook'])
	d.sel_succ_cb = d.lookup_weight(['candidate_selector.successor_codebook',
		'candidate_selector.succ_codebook.weight', 'candidate_selector.succ_codebook'])

	n_layers := if d.cfg.num_hidden_layers > 0 { d.cfg.num_hidden_layers } else { 5 }
	d.layers = []DFlashLayerWeights{cap: n_layers}
	for li in 0 .. n_layers {
		p0 := 'layers.${li}'
		p1 := 'model.layers.${li}'
		d.layers << DFlashLayerWeights{
			input_layernorm_w:          d.lookup_weight(['${p0}.input_layernorm.weight', '${p1}.input_layernorm.weight'])
			post_attention_layernorm_w: d.lookup_weight(['${p0}.post_attention_layernorm.weight', '${p1}.post_attention_layernorm.weight'])
			q_proj_w:                   d.lookup_weight(['${p0}.self_attn.q_proj.weight', '${p1}.self_attn.q_proj.weight'])
			k_proj_w:                   d.lookup_weight(['${p0}.self_attn.k_proj.weight', '${p1}.self_attn.k_proj.weight'])
			v_proj_w:                   d.lookup_weight(['${p0}.self_attn.v_proj.weight', '${p1}.self_attn.v_proj.weight'])
			o_proj_w:                   d.lookup_weight(['${p0}.self_attn.o_proj.weight', '${p1}.self_attn.o_proj.weight'])
			q_norm_w:                   d.lookup_weight(['${p0}.self_attn.q_norm.weight', '${p1}.self_attn.q_norm.weight'])
			k_norm_w:                   d.lookup_weight(['${p0}.self_attn.k_norm.weight', '${p1}.self_attn.k_norm.weight'])
			attn_conv_base_w:           d.lookup_weight(['${p0}.attention_conv.base_kernel', '${p1}.attention_conv.base_kernel', '${p0}.dynamic_conv.base_kernel'])
			attn_conv_proj_w:           d.lookup_weight(['${p0}.attention_conv.kernel_projection.weight', '${p1}.attention_conv.kernel_projection.weight', '${p0}.dynamic_conv.dyn_proj.weight'])
			mlp_conv_base_w:            d.lookup_weight(['${p0}.mlp_conv.base_kernel', '${p1}.mlp_conv.base_kernel'])
			mlp_conv_proj_w:            d.lookup_weight(['${p0}.mlp_conv.kernel_projection.weight', '${p1}.mlp_conv.kernel_projection.weight'])
			gate_proj_w:                d.lookup_weight(['${p0}.mlp.gate_proj.weight', '${p1}.mlp.gate_proj.weight'])
			up_proj_w:                  d.lookup_weight(['${p0}.mlp.up_proj.weight', '${p1}.mlp.up_proj.weight'])
			down_proj_w:                d.lookup_weight(['${p0}.mlp.down_proj.weight', '${p1}.mlp.down_proj.weight'])
		}
	}
}

pub fn (mut d DFlashDrafter) ensure_runtime_buffers(max_slots int, max_bsz int) ! {
	if !d.active || !cuda.is_cuda_enabled() {
		return
	}
	eff_slots := if max_slots > 0 { max_slots } else { 1 }
	eff_bsz := if max_bsz > 0 && max_bsz <= dflash_max_batch { max_bsz } else { dflash_max_batch }
	ring_cap := if d.cfg.sliding_window > 0 { d.cfg.sliding_window } else { 2048 }
	n_layers := if d.cfg.num_hidden_layers > 0 { d.cfg.num_hidden_layers } else { 5 }
	if d.scratch_ready && d.ring_slots >= eff_slots && d.scratch_bsz >= eff_bsz {
		return
	}
	d.free_runtime_buffers()

	kv_dim := u64(d.cfg.num_key_value_heads) * u64(d.cfg.head_dim)
	ring_layer_bytes := u64(eff_slots) * u64(ring_cap) * kv_dim * 2
	d.k_ring = []voidptr{cap: n_layers}
	d.v_ring = []voidptr{cap: n_layers}
	for _ in 0 .. n_layers {
		kr := cuda.malloc_device(ring_layer_bytes) or {
			d.free_runtime_buffers()
			return err
		}
		vr := cuda.malloc_device(ring_layer_bytes) or {
			cuda.free_device(kr)
			d.free_runtime_buffers()
			return err
		}
		_ = cuda.memset_async(kr, 0, ring_layer_bytes, cuda.Stream(unsafe { nil }))
		_ = cuda.memset_async(vr, 0, ring_layer_bytes, cuda.Stream(unsafe { nil }))
		d.k_ring << kr
		d.v_ring << vr
	}
	d.ring_slots = eff_slots
	d.ring_cap = ring_cap
	d.slot_valid_len = []int{len: eff_slots}
	d.slot_ring_end = []int{len: eff_slots}

	bs := u64(if d.cfg.block_size > 0 { d.cfg.block_size } else { 8 })
	h := u64(if d.cfg.hidden_size > 0 { d.cfg.hidden_size } else { 2048 })
	inter := u64(if d.cfg.intermediate_size > 0 { d.cfg.intermediate_size } else { int(h * 3) })
	q_dim := u64(d.cfg.num_attention_heads) * u64(d.cfg.head_dim)
	n_taps := u64(if d.cfg.target_layer_ids.len > 0 { d.cfg.target_layer_ids.len } else { 5 })
	tot_rows := u64(eff_bsz) * bs
	cap_rows_raw := if ring_cap > 0 && ring_cap < 2048 { ring_cap } else { 2048 }
	cap_rows_i := dflash_effective_tap_cap(cap_rows_raw)
	ctx_rows := if u64(cap_rows_i) > tot_rows { u64(cap_rows_i) } else { tot_rows }
	conv_groups := if d.cfg.conv_group_size > 0 { h / u64(d.cfg.conv_group_size) } else { h / 16 }
	conv_k := u64(if d.cfg.conv_kernel_size > 0 { d.cfg.conv_kernel_size } else { 2 })
	vocab := u64(if d.cfg.vocab_size > 0 { d.cfg.vocab_size } else { 248320 })
	sel_rank := u64(if d.cfg.selector_rank > 0 { d.cfg.selector_rank } else { 256 })

	d.tap_buf = cuda.malloc_device(ctx_rows * n_taps * h * 2)!
	d.ctx_proj_buf = cuda.malloc_device(ctx_rows * h * 2)!
	d.x_buf = cuda.malloc_device(tot_rows * h * 2)!
	d.x_norm_buf = cuda.malloc_device(tot_rows * h * 2)!
	d.x_norm_f16_buf = cuda.malloc_device(tot_rows * h * 2)!
	d.conv_dyn_buf = cuda.malloc_device(tot_rows * conv_groups * conv_k * 2 * 2)!
	d.conv_out_buf = cuda.malloc_device(tot_rows * h * 2)!
	d.q_buf = cuda.malloc_device(tot_rows * q_dim * 2)!
	d.k_buf = cuda.malloc_device(ctx_rows * kv_dim * 2)!
	d.v_buf = cuda.malloc_device(ctx_rows * kv_dim * 2)!
	d.attn_out_buf = cuda.malloc_device(tot_rows * q_dim * 2)!
	d.mlp_gate_buf = cuda.malloc_device(tot_rows * inter * 2)!
	d.mlp_up_buf = cuda.malloc_device(tot_rows * inter * 2)!
	d.mlp_out_buf = cuda.malloc_device(tot_rows * h * 2)!
	d.logits_f16_buf = cuda.malloc_device(tot_rows * vocab * 2)!
	d.logits_f32_buf = &f32(cuda.malloc_device(tot_rows * vocab * 4)!)
	d.sel_hidden_buf = cuda.malloc_device(tot_rows * sel_rank * 2)!
	d.d_root_tokens = &i32(cuda.malloc_device(u64(eff_bsz) * 4)!)
	d.d_slot_ids = &i32(cuda.malloc_device(u64(eff_bsz) * 4)!)
	d.d_ctx_lens = &i32(cuda.malloc_device(u64(eff_bsz) * 4)!)
	d.d_base_pos = &i32(cuda.malloc_device(u64(eff_bsz) * 4)!)
	d.d_ring_pos = &i32(cuda.malloc_device(u64(eff_bsz) * 4)!)
	d.d_out_tokens = &i32(cuda.malloc_device(tot_rows * 4)!)
	d.d_out_probs = &f32(cuda.malloc_device(tot_rows * 4)!)
	d.d_out_sum_sq = &f32(cuda.malloc_device(tot_rows * 4)!)
	d.h_out_tokens = &i32(cuda.malloc_host_pinned(tot_rows * 4)!)
	d.h_out_probs = &f32(cuda.malloc_host_pinned(tot_rows * 4)!)
	d.h_out_sum_sq = &f32(cuda.malloc_host_pinned(tot_rows * 4)!)
	d.d_tree_tokens = &i32(cuda.malloc_device(16 * 4)!)
	d.d_tree_parents = &i32(cuda.malloc_device(16 * 4)!)
	d.d_tree_scores = &f32(cuda.malloc_device(16 * 4)!)
	d.d_tree_count = &int(cuda.malloc_device(4)!)
	n_draft := if bs > 1 { bs - 1 } else { u64(1) }
	d.d_sel_scratch = cuda.malloc_device(u64(eff_bsz) * n_draft * 32 * 288)!
	d.scratch_bsz = eff_bsz
	d.tap_cap_rows = int(ctx_rows)
	d.scratch_ready = true
}

fn (mut d DFlashDrafter) free_runtime_buffers() {
	if cuda.is_cuda_enabled() {
		for p in d.k_ring {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		for p in d.v_ring {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		ptrs := [d.tap_buf, d.ctx_proj_buf, d.x_buf, d.x_norm_buf, d.x_norm_f16_buf,
			d.conv_dyn_buf, d.conv_out_buf,
			d.q_buf, d.k_buf, d.v_buf, d.attn_out_buf, d.mlp_gate_buf, d.mlp_up_buf, d.mlp_out_buf,
			d.logits_f16_buf, voidptr(d.logits_f32_buf), d.sel_hidden_buf, voidptr(d.d_root_tokens),
			voidptr(d.d_slot_ids), voidptr(d.d_ctx_lens), voidptr(d.d_base_pos),
			voidptr(d.d_ring_pos), voidptr(d.d_out_tokens), voidptr(d.d_out_probs),
			voidptr(d.d_out_sum_sq), voidptr(d.d_tree_tokens), voidptr(d.d_tree_parents),
			voidptr(d.d_tree_scores), voidptr(d.d_tree_count), d.d_sel_scratch]
		for p in ptrs {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		hptrs := [voidptr(d.h_out_tokens), voidptr(d.h_out_probs), voidptr(d.h_out_sum_sq)]
		for p in hptrs {
			if p != unsafe { nil } {
				cuda.free_host_pinned(p)
			}
		}
	}
	d.k_ring.clear()
	d.v_ring.clear()
	d.ring_slots, d.ring_cap, d.scratch_bsz, d.tap_cap_rows, d.scratch_ready = 0, 0, 0, 0, false
	d.tap_buf, d.ctx_proj_buf, d.x_buf, d.x_norm_buf = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.x_norm_f16_buf, d.conv_dyn_buf, d.conv_out_buf, d.q_buf = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.k_buf, d.v_buf, d.attn_out_buf, d.mlp_gate_buf = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.mlp_up_buf, d.mlp_out_buf, d.logits_f16_buf, d.logits_f32_buf = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.sel_hidden_buf, d.d_root_tokens, d.d_slot_ids, d.d_ctx_lens = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.d_base_pos, d.d_ring_pos, d.d_out_tokens, d.d_out_probs = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.d_out_sum_sq, d.h_out_tokens, d.h_out_probs, d.h_out_sum_sq = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.d_tree_tokens, d.d_tree_parents, d.d_tree_scores, d.d_tree_count, d.d_sel_scratch = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	if d.graph_bsz1 != unsafe { nil } || d.graph_exec_bsz1 != unsafe { nil } {
		cuda.graph_destroy_pair(d.graph_bsz1, d.graph_exec_bsz1)
		d.graph_bsz1, d.graph_exec_bsz1 = unsafe { nil }, unsafe { nil }
	}
	d.graph_bsz1_ready, d.graph_bsz1_warmed, d.graph_bsz1_failed = false, false, false
	if d.graph_tree != unsafe { nil } || d.graph_exec_tree != unsafe { nil } {
		cuda.graph_destroy_pair(d.graph_tree, d.graph_exec_tree)
		d.graph_tree, d.graph_exec_tree = unsafe { nil }, unsafe { nil }
	}
	d.graph_tree_ready, d.graph_tree_warmed, d.graph_tree_failed = false, false, false
}

fn (mut d DFlashDrafter) reset_dflash2_slot_meta(slot int) {
	if slot < 0 {
		return
	}
	if slot < d.slot_valid_len.len {
		d.slot_valid_len[slot] = 0
	}
	if slot < d.slot_ring_end.len {
		d.slot_ring_end[slot] = 0
	}
}

fn (mut d DFlashDrafter) note_ring_append(slot int, start_pos int, n_new int) {
	if slot < 0 || n_new <= 0 {
		return
	}
	for d.slot_valid_len.len <= slot {
		d.slot_valid_len << 0
		d.slot_ring_end << 0
	}
	cap := if d.ring_cap > 0 { d.ring_cap } else if d.cfg.sliding_window > 0 { d.cfg.sliding_window } else { 2048 }
	cur_v := d.slot_valid_len[slot]
	cur_end := d.slot_ring_end[slot]
	mut next_v := n_new
	if cur_v > 0 && start_pos == cur_end {
		next_v = cur_v + n_new
	} else if cur_v > 0 && start_pos < cur_end && start_pos >= cur_end - cur_v {
		next_v = (start_pos - (cur_end - cur_v)) + n_new
	}
	d.slot_valid_len[slot] = if next_v > cap { cap } else { next_v }
	d.slot_ring_end[slot] = start_pos + n_new
}

fn (d &DFlashDrafter) effective_ctx_len(slot int, req_ctx int, pos0 int) int {
	if slot < 0 || req_ctx <= 0 || slot >= d.slot_valid_len.len {
		return 0
	}
	v := d.slot_valid_len[slot]
	end_p := d.slot_ring_end[slot]
	if v <= 0 {
		return 0
	}
	cap := if d.ring_cap > 0 { d.ring_cap } else if d.cfg.sliding_window > 0 { d.cfg.sliding_window } else { 2048 }
	if pos0 == end_p {
		return contracts.clamp_dflash2_eff_ctx(req_ctx, v, cap)
	}
	if pos0 < end_p && pos0 > end_p - v {
		avail := pos0 - (end_p - v)
		return contracts.clamp_dflash2_eff_ctx(req_ctx, avail, cap)
	}
	return 0
}

fn (d &DFlashDrafter) ring_slot_index(pos0 int, eff_ctx int, idx int) int {
	cap := if d.ring_cap > 0 { d.ring_cap } else if d.cfg.sliding_window > 0 { d.cfg.sliding_window } else { 2048 }
	if eff_ctx <= 0 || idx < 0 || idx >= eff_ctx || pos0 < eff_ctx {
		return 0
	}
	return contracts.dflash2_ring_slot_index(pos0, eff_ctx, idx, cap)
}

// reset_dflash2_slot zeroes a single slot's circular KV ring slice across all draft layers.
fn (mut d DFlashDrafter) reset_dflash2_slot(slot int) {
	d.reset_dflash2_slot_meta(slot)
	if !d.active || !d.scratch_ready || !cuda.is_cuda_enabled() {
		return
	}
	if slot < 0 || slot >= d.ring_slots || d.ring_cap <= 0 {
		return
	}
	kv_dim := u64(d.cfg.num_key_value_heads) * u64(d.cfg.head_dim)
	slot_bytes := u64(d.ring_cap) * kv_dim * 2
	if slot_bytes == 0 {
		return
	}
	slot_off := u64(slot) * slot_bytes
	stream := cuda.Stream(unsafe { nil })
	for li in 0 .. d.k_ring.len {
		if d.k_ring[li] != unsafe { nil } {
			_ = cuda.memset_async(unsafe { voidptr(u64(d.k_ring[li]) + slot_off) }, 0,
				slot_bytes, stream)
		}
		if li < d.v_ring.len && d.v_ring[li] != unsafe { nil } {
			_ = cuda.memset_async(unsafe { voidptr(u64(d.v_ring[li]) + slot_off) }, 0,
				slot_bytes, stream)
		}
	}
}

// capture_target_tap extracts the target hidden state into the drafter's tap buffer
// when layer_idx is in cfg.target_layer_ids (O(1) fast skip otherwise).
pub fn (mut d DFlashDrafter) capture_target_tap(streams_f32 &f32, hidden_f16 voidptr, bsz int, rows int, num_streams int, hidden_dim int, layer_idx int, stream cuda.Stream) !bool {
	if !d.active || !d.gpu_ready {
		return false
	}
	tap_slot := d.target_layer_slot[layer_idx] or { return false }
	if !d.scratch_ready {
		d.ensure_runtime_buffers(dflash_max_batch, dflash_max_batch)!
	}
	cap := dflash_effective_tap_cap(d.tap_cap_rows)
	mut eff_rows := rows
	mut eff_streams := unsafe { &f32(streams_f32) }
	mut eff_hidden := unsafe { voidptr(hidden_f16) }
	if bsz == 1 && rows > cap {
		en, skip_i, _ := dflash_prefill_ring_window(0, rows, cap)
		skip := u64(skip_i)
		eff_rows = en
		if eff_streams != unsafe { nil } {
			eff_streams = unsafe { &f32(u64(eff_streams) + skip * u64(num_streams) * u64(hidden_dim) * 4) }
		}
		if eff_hidden != unsafe { nil } {
			eff_hidden = unsafe { voidptr(u64(eff_hidden) + skip * u64(hidden_dim) * 2) }
		}
	} else if bsz > 1 && bsz * rows > cap {
		eff_rows = if cap / bsz > 0 { cap / bsz } else { 1 }
	}
	rc := cuda.dflash2_tap_hc_mean_bf16(eff_streams, eff_hidden, d.tap_buf, bsz, eff_rows, num_streams,
		hidden_dim, tap_slot, d.cfg.target_layer_ids.len, stream)
	if rc != 0 {
		return error('dflash2_tap_hc_mean_bf16(layer=${layer_idx}, slot=${tap_slot}) failed: rc=${rc}')
	}
	return true
}

// append_context_kv projects captured target taps into each draft layer's circular
// sliding KV ring via es_dflash2_kv_ring_append_bf16.
pub fn (mut d DFlashDrafter) append_context_kv(slot_ids &i32, ring_pos &i32, bsz int, n_new int, stream cuda.Stream) ! {
	if !d.active || !d.gpu_ready || bsz <= 0 || n_new <= 0 {
		return
	}
	if !d.scratch_ready {
		d.ensure_runtime_buffers(dflash_max_batch, dflash_max_batch)!
	}
	cap := dflash_effective_tap_cap(d.tap_cap_rows)
	eff_new := if bsz * n_new > cap { cap / bsz } else { n_new }
	if eff_new <= 0 {
		return
	}
	total_rows := i32(bsz * eff_new)
	h := i32(d.cfg.hidden_size)
	n_taps := if d.cfg.target_layer_ids.len > 0 { d.cfg.target_layer_ids.len } else { 5 }
	kv_dim := i32(d.cfg.num_key_value_heads * d.cfg.head_dim)
	if d.fc_w != unsafe { nil } {
		rc_fc := cuda.gemv_dense(d.tap_buf, d.fc_w, d.ctx_proj_buf, total_rows, i32(n_taps) * h,
			h, 1, stream)
		if rc_fc != 0 {
			return error('dflash append_context_kv fc_proj failed: rc=${rc_fc}')
		}
		if d.hidden_norm_w != unsafe { nil } {
			rc_hn := cuda.rmsnorm_f16(d.ctx_proj_buf, d.hidden_norm_w, unsafe { nil },
				d.ctx_proj_buf, total_rows, h, d.cfg.rms_norm_eps, 0, 2, stream)
			if rc_hn != 0 {
				return error('dflash append_context_kv hidden_norm failed: rc=${rc_hn}')
			}
		}
	}
	for li, lw in d.layers {
		if li >= d.k_ring.len || li >= d.v_ring.len {
			break
		}
		if lw.k_proj_w == unsafe { nil } || lw.v_proj_w == unsafe { nil } {
			continue
		}
		rc_k := cuda.gemv_dense(d.ctx_proj_buf, lw.k_proj_w, d.k_buf, total_rows, h, kv_dim, 1,
			stream)
		if rc_k != 0 {
			return error('dflash append_context_kv layer ${li} k_proj failed: rc=${rc_k}')
		}
		rc_v := cuda.gemv_dense(d.ctx_proj_buf, lw.v_proj_w, d.v_buf, total_rows, h, kv_dim, 1,
			stream)
		if rc_v != 0 {
			return error('dflash append_context_kv layer ${li} v_proj failed: rc=${rc_v}')
		}
		rc_app := cuda.dflash2_kv_ring_append_bf16(d.k_buf, d.v_buf, d.k_ring[li], d.v_ring[li],
			lw.k_norm_w, slot_ids, ring_pos, bsz, eff_new, d.cfg.num_key_value_heads,
			d.cfg.head_dim, d.ring_cap, d.cfg.rope_theta, d.cfg.rms_norm_eps, stream)
		if rc_app != 0 {
			return error('dflash2_kv_ring_append_bf16(layer=${li}) failed: rc=${rc_app}')
		}
	}
	d.ctx_kv_appends += u64(bsz * eff_new)
}

fn (mut d DFlashDrafter) run_backbone_gpu(bsz int, embed_w voidptr, lm_head_fn fn (voidptr, voidptr, int) !, skip_root_row bool, cast_f32 bool, stream cuda.Stream) ! {
	bs := d.cfg.block_size
	total_rows := i32(bsz * bs)
	h := i32(d.cfg.hidden_size)
	inter := i32(d.cfg.intermediate_size)
	q_dim := i32(d.cfg.num_attention_heads * d.cfg.head_dim)
	kv_dim := i32(d.cfg.num_key_value_heads * d.cfg.head_dim)
	conv_dyn_dim := i32(dflash_conv_dyn_dim(d.cfg.hidden_size, d.cfg.conv_group_size,
		d.cfg.conv_kernel_size))

	eff_embed := if embed_w != unsafe { nil } { embed_w } else { d.embed_w }
	if eff_embed == unsafe { nil } {
		return error('dflash run_backbone_gpu: embed_w is nil')
	}
	rc_emb := cuda.dflash2_embed_block_bf16(d.d_root_tokens, i32(d.cfg.mask_token_id), eff_embed,
		d.x_buf, i32(bsz), i32(bs), h, i32(d.cfg.vocab_size), stream)
	if rc_emb != 0 {
		return error('dflash2_embed_block_bf16 failed: rc=${rc_emb}')
	}

	mut pending_res := unsafe { nil }
	for li, lw in d.layers {
		if lw.input_layernorm_w != unsafe { nil } {
			rc := if pending_res != unsafe { nil } {
				cuda.rmsnorm_f16(pending_res, lw.input_layernorm_w, d.x_buf, d.x_norm_buf,
					total_rows, h, d.cfg.rms_norm_eps, 1, 2, stream)
			} else {
				cuda.rmsnorm_f16(d.x_buf, lw.input_layernorm_w, unsafe { nil }, d.x_norm_buf,
					total_rows, h, d.cfg.rms_norm_eps, 0, 2, stream)
			}
			pending_res = unsafe { nil }
			if rc != 0 { return error('dflash layer ${li} input_layernorm failed: rc=${rc}') }
		} else if pending_res != unsafe { nil } {
			rc_ra := cuda.dflash2_residual_add_bf16(d.x_buf, pending_res, total_rows * h, stream)
			pending_res = unsafe { nil }
			if rc_ra != 0 { return error('dflash layer ${li} residual_add_bf16 failed: rc=${rc_ra}') }
		}
		// Causal dynamic depthwise convolution (attention input, side=0)
		mut attn_in := d.x_norm_buf
		has_attn_conv := lw.attn_conv_base_w != unsafe { nil } && lw.attn_conv_proj_w != unsafe { nil }
		if has_attn_conv {
			rc_dp := cuda.gemv_dense(d.x_norm_buf, lw.attn_conv_proj_w, d.conv_dyn_buf, total_rows,
				h, conv_dyn_dim, 1, stream)
			if rc_dp != 0 {
				return error('dflash layer ${li} attn_conv_proj failed: rc=${rc_dp}')
			}
			rc_cv := cuda.dflash2_dynamic_conv_bf16(d.x_norm_buf, lw.attn_conv_base_w,
				d.conv_dyn_buf, d.conv_out_buf, bsz, bs, d.cfg.hidden_size, d.cfg.conv_group_size,
				d.cfg.conv_kernel_size, 0, stream)
			if rc_cv != 0 {
				return error('dflash2_dynamic_conv_bf16(attn_in, layer=${li}) failed: rc=${rc_cv}')
			}
			attn_in = d.conv_out_buf
		}
		// Q/K/V projections + bidirectional sliding attention
		if lw.q_proj_w != unsafe { nil } && lw.k_proj_w != unsafe { nil }
			&& lw.v_proj_w != unsafe { nil } && lw.o_proj_w != unsafe { nil } {
			rc_qkv := cuda.gemv_dense_bf16_qkv(attn_in, lw.q_proj_w, lw.k_proj_w, lw.v_proj_w,
				d.q_buf, d.k_buf, d.v_buf, total_rows, h, q_dim, kv_dim, stream)
			if rc_qkv != 0 {
				return error('dflash layer ${li} qkv_proj failed: rc=${rc_qkv}')
			}
			kr := if li < d.k_ring.len { d.k_ring[li] } else { unsafe { nil } }
			vr := if li < d.v_ring.len { d.v_ring[li] } else { unsafe { nil } }
			rc_a := cuda.dflash2_bidir_sliding_attn_bf16(d.q_buf, d.k_buf, d.v_buf, kr, vr,
				lw.q_norm_w, lw.k_norm_w, d.d_slot_ids, d.d_ctx_lens, d.d_base_pos, d.attn_out_buf,
				bsz, bs, d.cfg.num_attention_heads, d.cfg.num_key_value_heads, d.cfg.head_dim,
				d.ring_cap, d.cfg.rope_theta, d.cfg.rms_norm_eps, stream)
			if rc_a != 0 {
				return error('dflash2_bidir_sliding_attn_bf16(layer=${li}) failed: rc=${rc_a}')
			}
			rc_o := cuda.gemv_dense(d.attn_out_buf, lw.o_proj_w, d.mlp_out_buf, total_rows, q_dim,
				h, 1, stream)
			if rc_o != 0 {
				return error('dflash layer ${li} o_proj failed: rc=${rc_o}')
			}
		}
		// Causal dynamic depthwise convolution (attention output, side=1) + fused post-attention norm
		mut attn_res_in := d.mlp_out_buf
		if has_attn_conv {
			rc_cv_out := cuda.dflash2_dynamic_conv_bf16(d.mlp_out_buf, lw.attn_conv_base_w,
				d.conv_dyn_buf, d.conv_out_buf, bsz, bs, d.cfg.hidden_size, d.cfg.conv_group_size,
				d.cfg.conv_kernel_size, 1, stream)
			if rc_cv_out != 0 {
				return error('dflash2_dynamic_conv_bf16(attn_out, layer=${li}) failed: rc=${rc_cv_out}')
			}
			attn_res_in = d.conv_out_buf
		}
		if lw.post_attention_layernorm_w != unsafe { nil } {
			rc_pn := cuda.rmsnorm_f16(attn_res_in, lw.post_attention_layernorm_w, d.x_buf,
				d.x_norm_buf, total_rows, h, d.cfg.rms_norm_eps, 1, 2, stream)
			if rc_pn != 0 {
				return error('dflash layer ${li} post_attn_norm failed: rc=${rc_pn}')
			}
		}
		// Causal dynamic depthwise convolution (MLP input, side=0)
		mut mlp_in := d.x_norm_buf
		has_mlp_conv := lw.mlp_conv_base_w != unsafe { nil } && lw.mlp_conv_proj_w != unsafe { nil }
		if has_mlp_conv {
			rc_mp := cuda.gemv_dense(d.x_norm_buf, lw.mlp_conv_proj_w, d.conv_dyn_buf, total_rows,
				h, conv_dyn_dim, 1, stream)
			if rc_mp != 0 {
				return error('dflash layer ${li} mlp_conv_proj failed: rc=${rc_mp}')
			}
			rc_mc := cuda.dflash2_dynamic_conv_bf16(d.x_norm_buf, lw.mlp_conv_base_w,
				d.conv_dyn_buf, d.conv_out_buf, bsz, bs, d.cfg.hidden_size, d.cfg.conv_group_size,
				d.cfg.conv_kernel_size, 0, stream)
			if rc_mc != 0 {
				return error('dflash2_dynamic_conv_bf16(mlp_in, layer=${li}) failed: rc=${rc_mc}')
			}
			mlp_in = d.conv_out_buf
		}
		// SwiGLU MLP + causal output conv (side=1) + BF16 residual add
		if lw.gate_proj_w != unsafe { nil } && lw.up_proj_w != unsafe { nil }
			&& lw.down_proj_w != unsafe { nil } {
			if cuda.gemv_dense_bf16_gate_up_swiglu(mlp_in, lw.gate_proj_w, lw.up_proj_w,
				d.mlp_gate_buf, total_rows, h, inter, stream) != 0 {
				if cuda.gemv_dense(mlp_in, lw.gate_proj_w, d.mlp_gate_buf, total_rows, h, inter,
					1, stream) != 0
					|| cuda.gemv_dense(mlp_in, lw.up_proj_w, d.mlp_up_buf, total_rows, h, inter,
					1, stream) != 0
					|| cuda.dflash2_swiglu_bf16(d.mlp_gate_buf, d.mlp_up_buf, d.mlp_gate_buf,
					total_rows, inter, stream) != 0 {
					return error('dflash layer ${li} gate_up_swiglu failed')
				}
			}
			rc_d := cuda.gemv_dense(d.mlp_gate_buf, lw.down_proj_w, d.mlp_out_buf, total_rows,
				inter, h, 1, stream)
			if rc_d != 0 {
				return error('dflash layer ${li} down_proj failed: rc=${rc_d}')
			}
			mut mlp_res_in := d.mlp_out_buf
			if has_mlp_conv {
				rc_mc_out := cuda.dflash2_dynamic_conv_bf16(d.mlp_out_buf, lw.mlp_conv_base_w,
					d.conv_dyn_buf, d.conv_out_buf, bsz, bs, d.cfg.hidden_size,
					d.cfg.conv_group_size, d.cfg.conv_kernel_size, 1, stream)
				if rc_mc_out != 0 {
					return error('dflash2_dynamic_conv_bf16(mlp_out, layer=${li}) failed: rc=${rc_mc_out}')
				}
				mlp_res_in = d.conv_out_buf
			}
			pending_res = mlp_res_in
		}
	}
	if d.norm_w != unsafe { nil } {
		rc_fn := if pending_res != unsafe { nil } {
			cuda.rmsnorm_f16(pending_res, d.norm_w, d.x_buf, d.x_norm_buf, total_rows, h,
				d.cfg.rms_norm_eps, 1, 2, stream)
		} else {
			cuda.rmsnorm_f16(d.x_buf, d.norm_w, unsafe { nil }, d.x_norm_buf, total_rows, h,
				d.cfg.rms_norm_eps, 0, 2, stream)
		}
		if rc_fn != 0 { return error('dflash final norm failed: rc=${rc_fn}') }
	} else if pending_res != unsafe { nil } {
		rc_ra := cuda.dflash2_residual_add_bf16(d.x_buf, pending_res, total_rows * h, stream)
		if rc_ra != 0 { return error('dflash final residual_add_bf16 failed: rc=${rc_ra}') }
	}
	if d.sel_proj_w != unsafe { nil } {
		rc_sp := cuda.gemv_dense(d.x_norm_buf, d.sel_proj_w, d.sel_hidden_buf, total_rows, h,
			i32(d.cfg.selector_rank), 1, stream)
		if rc_sp != 0 { return error('dflash selector proj failed: rc=${rc_sp}') }
	}
	if skip_root_row && bsz == 1 && bs > 1 {
		row_off := u64(h) * 2
		rc_b2h := cuda.dflash2_cast_bf16_to_f16(unsafe { voidptr(u64(d.x_norm_buf) + row_off) },
			unsafe { voidptr(u64(d.x_norm_f16_buf) + row_off) }, (total_rows - 1) * h, stream)
		if rc_b2h != 0 { return error('dflash cast_bf16_to_f16 failed: rc=${rc_b2h}') }
		lm_head_fn(unsafe { voidptr(u64(d.x_norm_f16_buf) + row_off) }, d.logits_f16_buf, bs - 1)!
	} else {
		rc_b2h := cuda.dflash2_cast_bf16_to_f16(d.x_norm_buf, d.x_norm_f16_buf, total_rows * h, stream)
		if rc_b2h != 0 { return error('dflash cast_bf16_to_f16 failed: rc=${rc_b2h}') }
		lm_head_fn(d.x_norm_f16_buf, d.logits_f16_buf, int(total_rows))!
	}
	if cast_f32 {
		eff_vocab := if d.draft_short_vocab > 0 && d.draft_vocab_map != unsafe { nil } { d.draft_short_vocab } else { d.cfg.vocab_size }
		rc_c := cuda.cast_f16_to_f32(d.logits_f16_buf, d.logits_f32_buf,
			total_rows * i32(eff_vocab), stream)
		if rc_c != 0 {
			return error('dflash logits cast failed: rc=${rc_c}')
		}
	}
}

pub fn (mut d DFlashDrafter) set_draft_vocab_map(short_vocab int, vocab_map &i32) {
	eff_short := if short_vocab > 0 && vocab_map != unsafe { nil } { short_vocab } else { 0 }
	if d.graph_bsz1_ready && d.graph_bsz1_short_vocab != eff_short {
		if d.graph_bsz1 != unsafe { nil } || d.graph_exec_bsz1 != unsafe { nil } { cuda.graph_destroy_pair(d.graph_bsz1, d.graph_exec_bsz1) }
		d.graph_bsz1, d.graph_exec_bsz1, d.graph_bsz1_ready, d.graph_bsz1_warmed = unsafe { nil }, unsafe { nil }, false, false
	}
	if d.graph_tree_ready && d.graph_tree_short_vocab != eff_short {
		if d.graph_tree != unsafe { nil } || d.graph_exec_tree != unsafe { nil } { cuda.graph_destroy_pair(d.graph_tree, d.graph_exec_tree) }
		d.graph_tree, d.graph_exec_tree, d.graph_tree_ready, d.graph_tree_warmed = unsafe { nil }, unsafe { nil }, false, false
	}
	d.draft_short_vocab = eff_short
	d.draft_vocab_map = if eff_short > 0 { vocab_map } else { unsafe { nil } }
}

fn (mut d DFlashDrafter) run_or_capture_graph(is_tree bool, stream cuda.Stream, body fn () !) ! {
	ready := if is_tree { d.graph_tree_ready } else { d.graph_bsz1_ready }
	exec := if is_tree { d.graph_exec_tree } else { d.graph_exec_bsz1 }
	warmed := if is_tree { d.graph_tree_warmed } else { d.graph_bsz1_warmed }
	tag := if is_tree { 'tree' } else { 'bsz=1' }
	if ready && exec != unsafe { nil } {
		rc := cuda.graph_launch(exec, stream)
		if rc != 0 { return error('dflash2 ${tag} cudaGraphLaunch failed: rc=${rc}') }
		return
	}
	if !warmed {
		body()!
		if is_tree { d.graph_tree_warmed = true } else { d.graph_bsz1_warmed = true }
		return
	}
	_ = cuda.stream_synchronize(stream)
	rc_bc := cuda.stream_begin_capture(stream)
	if rc_bc != 0 {
		eprintln('[dflash] ${tag} CUDA graph begin_capture failed: rc=${rc_bc}; falling back to eager')
		if is_tree { d.graph_tree_failed = true } else { d.graph_bsz1_failed = true }
		body()!
		return
	}
	mut cap_err := ''
	body() or { cap_err = err.msg() }
	mut gr, mut ex := cuda.Graph(unsafe { nil }), cuda.GraphExec(unsafe { nil })
	rc_ec := cuda.stream_end_capture_and_instantiate(stream, &gr, &ex)
	if cap_err.len > 0 || rc_ec != 0 || ex == unsafe { nil } {
		if gr != unsafe { nil } || ex != unsafe { nil } { cuda.graph_destroy_pair(gr, ex) }
		eprintln('[dflash] ${tag} CUDA graph capture failed (rc_ec=${rc_ec}, err=${cap_err}); falling back to eager')
		if is_tree { d.graph_tree_failed = true } else { d.graph_bsz1_failed = true }
		body()!
		return
	}
	if is_tree {
		d.graph_tree, d.graph_exec_tree, d.graph_tree_ready, d.graph_tree_short_vocab = gr, ex, true, d.draft_short_vocab
	} else {
		d.graph_bsz1, d.graph_exec_bsz1, d.graph_bsz1_ready, d.graph_bsz1_short_vocab = gr, ex, true, d.draft_short_vocab
	}
	rc_gl := cuda.graph_launch(ex, stream)
	if rc_gl != 0 { return error('dflash2 ${tag} cudaGraphLaunch(first) failed: rc=${rc_gl}') }
}

fn (mut d DFlashDrafter) run_backbone_and_select_f16(bsz int, embed_w voidptr, lm_head_fn fn (voidptr, voidptr, int) !, skip_root bool, stream cuda.Stream) ! {
	d.run_backbone_gpu(bsz, embed_w, lm_head_fn, skip_root, false, stream)!
	has_root_row := if skip_root { 0 } else { 1 }
	rc_sel := if d.draft_short_vocab > 0 && d.draft_vocab_map != unsafe { nil } {
		cuda.dflash2_select_chain_f16_mapped(d.logits_f16_buf, d.sel_hidden_buf, d.sel_pred_cb,
			d.sel_succ_cb, d.d_root_tokens, d.draft_vocab_map, d.d_out_tokens, d.d_out_probs,
			d.d_out_sum_sq, bsz, d.cfg.block_size, d.draft_short_vocab, d.cfg.vocab_size,
			d.cfg.selector_rank, d.cfg.selector_top_k, has_root_row, d.d_sel_scratch, stream)
	} else {
		cuda.dflash2_select_chain_f16(d.logits_f16_buf, d.sel_hidden_buf, d.sel_pred_cb,
			d.sel_succ_cb, d.d_root_tokens, d.d_out_tokens, d.d_out_probs, d.d_out_sum_sq, bsz,
			d.cfg.block_size, d.cfg.vocab_size, d.cfg.selector_rank, d.cfg.selector_top_k,
			has_root_row, d.d_sel_scratch, stream)
	}
	if rc_sel != 0 {
		return error('dflash2_select_chain_f16 failed: rc=${rc_sel}')
	}
}

fn (mut d DFlashDrafter) run_single_draft_block_gpu(root_tokens []i32, slot_ids []i32, eff_ctx_lens []i32, base_pos []i32, embed_w voidptr, lm_head_fn fn (voidptr, voidptr, int) !, bsz int, stream cuda.Stream) !([][]u32, [][]f32, [][]f32) {
	bsz_bytes := u64(bsz) * 4
	_ = cuda.memcpy_async(d.d_root_tokens, root_tokens.data, bsz_bytes,
		cuda.cuda_memcpy_host_to_device, stream)
	_ = cuda.memcpy_async(d.d_slot_ids, slot_ids.data, bsz_bytes, cuda.cuda_memcpy_host_to_device,
		stream)
	_ = cuda.memcpy_async(d.d_ctx_lens, eff_ctx_lens.data, bsz_bytes, cuda.cuda_memcpy_host_to_device,
		stream)
	_ = cuda.memcpy_async(d.d_base_pos, base_pos.data, bsz_bytes, cuda.cuda_memcpy_host_to_device,
		stream)

	skip_root := bsz == 1 && d.cfg.block_size > 1
	use_f32_fallback := d.logits_f16_buf == unsafe { nil }
	can_graph := bsz == 1 && cuda.is_cuda_enabled() && !d.graph_bsz1_failed && !use_f32_fallback
	if can_graph {
		mut d_ref := unsafe { &DFlashDrafter(d) }
		d.run_or_capture_graph(false, stream, fn [mut d_ref, bsz, embed_w, lm_head_fn, skip_root, stream] () ! {
			d_ref.run_backbone_and_select_f16(bsz, embed_w, lm_head_fn, skip_root, stream)!
		})!
	} else if use_f32_fallback {
		d.run_backbone_gpu(bsz, embed_w, lm_head_fn, false, true, stream)!
		rc_sel := cuda.dflash2_select_chain_bf16(d.logits_f32_buf, d.sel_hidden_buf,
			d.sel_pred_cb, d.sel_succ_cb, d.d_root_tokens, d.d_out_tokens, d.d_out_probs,
			d.d_out_sum_sq, bsz, d.cfg.block_size, d.cfg.vocab_size, d.cfg.selector_rank,
			d.cfg.selector_top_k, stream)
		if rc_sel != 0 { return error('dflash2_select_chain failed: rc=${rc_sel}') }
	} else {
		d.run_backbone_and_select_f16(bsz, embed_w, lm_head_fn, skip_root, stream)!
	}
	bs := d.cfg.block_size
	n_draft := if bs > 1 { bs - 1 } else { 1 }
	tot := bsz * n_draft
	if d.h_out_tokens == unsafe { nil } || d.h_out_probs == unsafe { nil }
		|| d.h_out_sum_sq == unsafe { nil } {
		return error('forward_draft_block: pinned host output buffers not allocated')
	}
	_ = cuda.memcpy_async(voidptr(d.h_out_tokens), d.d_out_tokens, u64(tot) * 4,
		cuda.cuda_memcpy_device_to_host, stream)
	_ = cuda.memcpy_async(voidptr(d.h_out_probs), d.d_out_probs, u64(tot) * 4,
		cuda.cuda_memcpy_device_to_host, stream)
	_ = cuda.memcpy_async(voidptr(d.h_out_sum_sq), d.d_out_sum_sq, u64(tot) * 4,
		cuda.cuda_memcpy_device_to_host, stream)
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('forward_draft_block stream_synchronize failed: rc=${rc_sync}')
	}

	mut out_toks := [][]u32{cap: bsz}
	mut out_probs := [][]f32{cap: bsz}
	mut out_sq := [][]f32{cap: bsz}
	for b in 0 .. bsz {
		mut bt := []u32{cap: n_draft}
		mut bp := []f32{cap: n_draft}
		mut bq := []f32{cap: n_draft}
		for i in 0 .. n_draft {
			idx := b * n_draft + i
			unsafe {
				bt << u32(d.h_out_tokens[idx])
				bp << d.h_out_probs[idx]
				bq << d.h_out_sum_sq[idx]
			}
		}
		out_toks << bt
		out_probs << bp
		out_sq << bq
	}
	return out_toks, out_probs, out_sq
}

pub fn (mut d DFlashDrafter) forward_draft_block(root_tokens []i32, slot_ids []i32, ctx_lens []i32, base_pos []i32, embed_w voidptr, lm_head_fn fn (voidptr, voidptr, int) !, bsz int, stream cuda.Stream) !DFlashChainResult {
	if !d.active || !d.gpu_ready {
		return error('forward_draft_block: drafter not GPU-ready')
	}
	if bsz < 1 || bsz > dflash_max_batch {
		return error('forward_draft_block: bsz=${bsz} out of range 1..${dflash_max_batch}')
	}
	if root_tokens.len < bsz || slot_ids.len < bsz || ctx_lens.len < bsz || base_pos.len < bsz {
		return error('forward_draft_block: input arrays shorter than bsz=${bsz}')
	}
	if !d.scratch_ready || d.scratch_bsz < bsz {
		d.ensure_runtime_buffers(dflash_max_batch, dflash_max_batch)!
	}
	t0 := time.sys_mono_now()
	mut eff_ctx_lens := []i32{len: bsz}
	for b in 0 .. bsz {
		if ctx_lens[b] == 0 && slot_ids[b] >= 0 {
			d.reset_dflash2_slot(int(slot_ids[b]))
		}
		eff_ctx_lens[b] = i32(d.effective_ctx_len(int(slot_ids[b]), int(ctx_lens[b]), int(base_pos[b])))
	}
	mut out_toks, mut out_probs, mut out_sq := d.run_single_draft_block_gpu(root_tokens, slot_ids,
		eff_ctx_lens, base_pos, embed_w, lm_head_fn, bsz, stream)!
	if bsz == 1 && out_toks.len == 1 && out_toks[0].len >= 7
		&& dflash_should_chain_block2(out_probs[0], dflash_chain_block2_thresh) {
		root2 := [i32(out_toks[0][out_toks[0].len - 1])]
		base_pos2 := [i32(base_pos[0] + i32(out_toks[0].len))]
		if b2_toks, b2_probs, b2_sq := d.run_single_draft_block_gpu(root2, slot_ids, eff_ctx_lens,
			base_pos2, embed_w, lm_head_fn, 1, stream) {
			if b2_toks.len == 1 && b2_toks[0].len > 0 {
				out_toks[0] << b2_toks[0]
				out_probs[0] << b2_probs[0]
				out_sq[0] << b2_sq[0]
				d.total_block2_chains++
			}
		}
	}
	us := f64(time.sys_mono_now() - t0) / 1000.0
	d.last_draft_us = us
	d.total_draft_us += us
	d.total_drafts += u64(bsz)
	return DFlashChainResult{
		tokens: out_toks
		probs:  out_probs
		sum_sq: out_sq
	}
}

pub fn dflash_tree_bucket(n int) int {
	for b in dflash_tree_buckets {
		if n <= b {
			return b
		}
	}
	return 15
}

pub fn choose_tree_count(joint_probs []f32, row_cost f32) int {
	if joint_probs.len < 3 {
		return joint_probs.len
	}
	cost := if row_cost < 0.0 { f32(0.0) } else { row_cost }
	mut best_k := dflash_tree_buckets[0]
	mut best_ev := f32(-1.0)
	mut cum_p := f32(0.0)
	mut idx := 0
	for b in dflash_tree_buckets {
		if b > joint_probs.len {
			break
		}
		for idx < b {
			p := joint_probs[idx]
			cum_p += if p < 0.0 { f32(0.0) } else if p > 1.0 { f32(1.0) } else { p }
			idx++
		}
		ev := cum_p / (f32(1.0) + cost * f32(b - 1))
		if ev > best_ev {
			best_ev = ev
			best_k = b
		}
	}
	return best_k
}

pub fn (mut d DFlashDrafter) forward_draft_tree(root_token i32, slot_id i32, ctx_len i32, base_pos i32, embed_w voidptr, lm_head_fn fn (voidptr, voidptr, int) !, max_nodes int, branch_factor int, stream cuda.Stream) !DFlashTreeResult {
	if !d.active || !d.gpu_ready {
		return error('forward_draft_tree: drafter not GPU-ready')
	}
	if !d.scratch_ready {
		d.ensure_runtime_buffers(dflash_max_batch, dflash_max_batch)!
	}
	t0 := time.sys_mono_now()
	eff_max := if max_nodes > 0 && max_nodes <= 15 { max_nodes } else { 15 }
	eff_bf := if branch_factor > 0 { branch_factor } else { 4 }
	h_root, h_slot := [root_token], [slot_id]
	h_ctx := [i32(d.effective_ctx_len(int(slot_id), int(ctx_len), int(base_pos)))]
	h_pos := [base_pos]
	_ = cuda.memcpy_async(d.d_root_tokens, h_root.data, 4, cuda.cuda_memcpy_host_to_device, stream)
	_ = cuda.memcpy_async(d.d_slot_ids, h_slot.data, 4, cuda.cuda_memcpy_host_to_device, stream)
	_ = cuda.memcpy_async(d.d_ctx_lens, h_ctx.data, 4, cuda.cuda_memcpy_host_to_device, stream)
	_ = cuda.memcpy_async(d.d_base_pos, h_pos.data, 4, cuda.cuda_memcpy_host_to_device, stream)

	use_f16 := d.logits_f16_buf != unsafe { nil }
	skip_root := use_f16 && d.cfg.block_size > 1
	if cuda.is_cuda_enabled() && !d.graph_tree_failed && use_f16 {
		mut d_ref := unsafe { &DFlashDrafter(d) }
		d.run_or_capture_graph(true, stream, fn [mut d_ref, embed_w, lm_head_fn, skip_root, stream] () ! {
			d_ref.run_backbone_gpu(1, embed_w, lm_head_fn, skip_root, false, stream)!
		})!
	} else {
		d.run_backbone_gpu(1, embed_w, lm_head_fn, skip_root, !use_f16, stream)!
	}

	use_short_vocab := d.draft_short_vocab > 0 && d.draft_vocab_map != unsafe { nil }
	eff_vocab := if use_short_vocab { d.draft_short_vocab } else { d.cfg.vocab_size }
	rc_tree := if use_f16 {
		vmap := if use_short_vocab { d.draft_vocab_map } else { unsafe { nil } }
		has_root_row := if skip_root { 0 } else { 1 }
		cuda.dflash2_select_tree_f16_mapped(d.logits_f16_buf, d.sel_hidden_buf, d.sel_pred_cb,
			d.sel_succ_cb, root_token, vmap, d.d_tree_tokens, d.d_tree_parents, d.d_tree_scores,
			d.d_tree_count, d.cfg.block_size, eff_vocab, d.cfg.vocab_size, d.cfg.selector_rank,
			d.cfg.selector_top_k, eff_max, eff_bf, has_root_row, d.d_sel_scratch, stream)
	} else {
		cuda.dflash2_select_tree_bf16(d.logits_f32_buf, d.sel_hidden_buf, d.sel_pred_cb,
			d.sel_succ_cb, root_token, d.d_tree_tokens, d.d_tree_parents, d.d_tree_scores,
			d.d_tree_count, d.cfg.block_size, d.cfg.vocab_size, d.cfg.selector_rank,
			d.cfg.selector_top_k, eff_max, eff_bf, stream)
	}
	if rc_tree != 0 {
		return error('dflash2_select_tree failed: rc=${rc_tree}')
	}
	mut h_cnt := [0]
	mut h_toks, mut h_parents, mut h_scores := []i32{len: eff_max}, []i32{len: eff_max}, []f32{len: eff_max}
	_ = cuda.memcpy_async(h_cnt.data, d.d_tree_count, 4, cuda.cuda_memcpy_device_to_host, stream)
	_ = cuda.memcpy_async(h_toks.data, d.d_tree_tokens, u64(eff_max) * 4, cuda.cuda_memcpy_device_to_host, stream)
	_ = cuda.memcpy_async(h_parents.data, d.d_tree_parents, u64(eff_max) * 4, cuda.cuda_memcpy_device_to_host, stream)
	_ = cuda.memcpy_async(h_scores.data, d.d_tree_scores, u64(eff_max) * 4, cuda.cuda_memcpy_device_to_host, stream)
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('forward_draft_tree stream_synchronize failed: rc=${rc_sync}')
	}

	mut n := h_cnt[0]
	if n < 0 { n = 0 }
	if n > eff_max { n = eff_max }
	min_spine := if d.cfg.block_size < n { d.cfg.block_size } else { n }
	mut toks := []u32{len: n, init: u32(h_toks[index])}
	mut parents := []i32{len: n, init: h_parents[index]}
	mut scores := []f32{len: n, init: h_scores[index]}
	if n >= 3 {
		plan := draft.staircut_admit_merged_tree(toks[..min_spine], scores[..min_spine], toks[min_spine..], parents[min_spine..], scores[min_spine..], []u32{}, f32(0.0), &d.prob_deciles, dflash_tree_row_cost, n)
		pruned := if plan.tokens.len >= min_spine { plan.tokens.len } else { choose_tree_count(scores[..n], dflash_tree_row_cost) }
		n = if pruned < min_spine { min_spine } else if pruned > n { n } else { pruned }
		toks = toks[..n]
		parents = parents[..n]
		scores = scores[..n]
	}
	us := f64(time.sys_mono_now() - t0) / 1000.0
	d.last_draft_us = us
	d.total_draft_us += us
	d.total_drafts++
	return DFlashTreeResult{
		tokens:  toks
		parents: parents
		scores:  scores
		bucket:  dflash_tree_bucket(n)
	}
}

pub fn should_dispatch_dflash_tree_verify(spec_tree_enabled bool, kv_codec string, is_dry bool, is_prefill bool, draft_len int, parents_len int, loop_passes int, want_logprobs bool, logit_bias_len int, has_grammar bool, temp f32, eff_temp f32, rep_pen f32, pres_pen f32, freq_pen f32, has_think_ctrl bool, in_thinking bool, think_budget int, think_used int, batch_len int) bool {
	if !spec_tree_enabled || is_dry || is_prefill || batch_len <= 0 { return false }
	if kv_codec != 'tree_verify' && kv_codec != 'nvfp4' { return false }
	if draft_len < 2 || draft_len > 15 || parents_len != draft_len { return false }
	if loop_passes != 1 || want_logprobs || logit_bias_len > 0 || has_grammar { return false }
	if rep_pen != 1.0 || pres_pen != 0.0 || freq_pen != 0.0 || !draft.supports_coupled_tree_verify(temp, eff_temp) { return false }
	if (temp > 0.0 || eff_temp > 0.0) && !draft.verify_tree_coupled_non_greedy([]u32{}, []i32{}, [][]f64{}, [][]f64{}, if eff_temp > temp { eff_temp } else { temp }, 0, 0).non_greedy { return false }
	if has_think_ctrl && in_thinking && think_budget > 0 && (think_budget - think_used) <= 16 { return false }
	return true
}

pub fn truncate_tree_accepted_on_stop(acc []u32, bonus u32, stop_ids []u32) ([]u32, u32, bool) {
	for k, tok in acc {
		if tok in stop_ids { return acc[..k].clone(), tok, true }
	}
	return acc, bonus, bonus in stop_ids
}

pub fn (mut d DFlashDrafter) propose_block(candidate_tokens []u32, draft_probs []f32, sum_sq_probs []f32) ([]u32, []f32) {
	if !d.loaded || !d.active || candidate_tokens.len == 0 {
		return []u32{}, []f32{}
	}
	max_len := if d.cfg.block_size > 0 && candidate_tokens.len > d.cfg.block_size {
		d.cfg.block_size
	} else {
		candidate_tokens.len
	}
	toks := candidate_tokens[..max_len]
	probs := if draft_probs.len >= max_len { draft_probs[..max_len] } else { draft_probs }
	sq := if sum_sq_probs.len >= max_len { sum_sq_probs[..max_len] } else { sum_sq_probs }
	return d.trim_draft(toks, probs, sq)
}

pub fn (mut d DFlashDrafter) close() {
	d.free_runtime_buffers()
	if cuda.is_cuda_enabled() {
		for _, ptr in d.weight_ptrs {
			if ptr != unsafe { nil } {
				cuda.free_device(ptr)
			}
		}
		for _, ptr in d.pinned_ptrs {
			if ptr != unsafe { nil } {
				cuda.free_host_pinned(ptr)
			}
		}
	}
	d.weight_ptrs.clear()
	d.pinned_ptrs.clear()
	d.layers.clear()
	d.fc_w = unsafe { nil }
	d.hidden_norm_w = unsafe { nil }
	d.norm_w = unsafe { nil }
	d.sel_proj_w = unsafe { nil }
	d.sel_pred_cb = unsafe { nil }
	d.sel_succ_cb = unsafe { nil }
	d.embed_w = unsafe { nil }
	d.gpu_ready = false
}

pub fn causal_confidence_trim(draft_tokens []u32, draft_probs []f32, sum_sq_probs []f32, thresh f32) ([]u32, []f32) {
	if draft_tokens.len == 0 {
		return []u32{}, []f32{}
	}
	mut n := draft_tokens.len
	if draft_probs.len < n {
		n = draft_probs.len
	}
	if sum_sq_probs.len < n {
		n = sum_sq_probs.len
	}
	if n == 0 {
		p0 := if draft_probs.len > 0 { [draft_probs[0]] } else { [f32(1.0)] }
		return [draft_tokens[0]], p0
	}
	mut cum_prod := f32(1.0)
	mut keep := 0
	for i := 0; i < n; i++ {
		if cum_prod * sum_sq_probs[i] >= thresh {
			keep = i + 1
		} else {
			break
		}
		cum_prod *= draft_probs[i]
	}
	if keep < 1 {
		keep = 1
	}
	return draft_tokens[..keep].clone(), draft_probs[..keep].clone()
}

pub fn (mut d DFlashDrafter) trim_draft(draft_tokens []u32, draft_probs []f32, sum_sq_probs []f32) ([]u32, []f32) {
	kept_toks, kept_probs := causal_confidence_trim(draft_tokens, draft_probs, sum_sq_probs,
		d.confidence_thresh)
	d.total_drafts++
	if draft_tokens.len > kept_toks.len {
		d.trimmed_tokens += u64(draft_tokens.len - kept_toks.len)
	}
	return kept_toks, kept_probs
}
