module dflash

import contracts
import cuda
import draft.control
import loader.exlr8
import loader.fitq
import loader.manifest
import sync
import sys

@[heap]
struct CjkHeadBlockCache {
pub mut:
	mu          sync.Mutex
	ready       bool
	prompt_text string
	blk         contracts.CjkHeadBlock
}

const model_cjk_head_block_cache = &CjkHeadBlockCache{}

pub fn set_cjk_head_block_vocab_cfg(vocab_strs []string, enabled bool) {
	mut c := unsafe { model_cjk_head_block_cache }
	c.mu.@lock()
	defer { c.mu.unlock() }
	if vocab_strs.len == 0 {
		c.ready = false
		c.prompt_text = ''
		c.blk = contracts.CjkHeadBlock{}
		return
	}
	c.blk = contracts.build_cjk_head_block(vocab_strs, contracts.CjkHeadBlockConfig{
		enabled: enabled
	})
	c.ready = enabled
}

pub fn set_cjk_head_block_prompt(prompt_text string) {
	mut c := unsafe { model_cjk_head_block_cache }
	c.mu.@lock()
	defer { c.mu.unlock() }
	c.prompt_text = prompt_text
}

pub fn apply_cached_cjk_head_block_candidates(mut row []f32, cand_ids []u32) bool {
	if row.len == 0 || cand_ids.len != row.len {
		return false
	}
	mut c := unsafe { model_cjk_head_block_cache }
	c.mu.@lock()
	if !c.ready || c.blk.blocked_count == 0 {
		c.mu.unlock()
		return false
	}
	blk := c.blk
	prompt_text := c.prompt_text
	c.mu.unlock()
	if prompt_text.len > 0 && contracts.text_contains_cjk(prompt_text) {
		return false
	}
	if !blk.should_apply(prompt_text) {
		return false
	}
	mut is_identity := row.len == blk.vocab_size
	if is_identity {
		for ci, tid in cand_ids {
			if int(tid) != ci {
				is_identity = false
				break
			}
		}
	}
	if is_identity {
		mut applied := false
		for id in blk.blocked_ids {
			if id >= 0 && id < row.len {
				row[id] = f32(-1e30)
				applied = true
			}
		}
		return applied
	}
	mut masked := false
	for ci, tid in cand_ids {
		id := int(tid)
		if id >= 0 && id < blk.vocab_size && !blk.allowed_mask.is_allowed(id) {
			row[ci] = f32(-1e30)
			masked = true
		}
	}
	return masked
}

pub fn (d &DFlashDrafter) resolve_eos_tokens(gen_config_eos []int, config_eos []int, vocab_strs []string) contracts.EosResolutionResult {
	return contracts.resolve_eos_tokens_3tier(gen_config_eos, config_eos, vocab_strs,
		d.cfg.vocab_size)
}

pub fn (d &DFlashDrafter) metrics_snapshot() contracts.DFlashMetricsSnapshot {
	return contracts.DFlashMetricsSnapshot{
		total_drafts:        d.total_drafts
		trimmed_tokens:      d.trimmed_tokens
		ctx_kv_appends:      d.ctx_kv_appends
		draft_short_vocab:   d.draft_short_vocab
		total_block2_chains: d.total_block2_chains
		total_draft_us:      d.total_draft_us
	}
}

pub const dflash_max_batch = contracts.dflash_max_batch
pub const dflash_min_tap_cap_rows = 512
pub const dflash_chain_block2_thresh = f32(0.75)
pub const dflash_tree_buckets = [3, 5, 7, 11, 15]
pub const dflash_tree_row_cost = f32(0.025)
pub const dflash_banded_band0_end = 98304
pub const dflash_banded_band1_start = 247936
pub const dflash_banded_band1_end = 248320
pub const dflash_banded_eff_vocab = 98688
pub const dflash_banded_offset = 149632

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
	mlp_fp8_e4m3          bool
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
	gate_proj_fp8              &u8  = unsafe { nil }
	gate_proj_sc               &f32 = unsafe { nil }
	up_proj_fp8                &u8  = unsafe { nil }
	up_proj_sc                 &f32 = unsafe { nil }
	down_proj_fp8              &u8  = unsafe { nil }
	down_proj_sc               &f32 = unsafe { nil }
}

pub type DFlashChainResult = contracts.DFlashChainResult

pub struct DFlashTreeResult {
pub:
	tokens  []u32
	parents []i32
	scores  []f32
	bucket  int
}

// DFlashMlpFP8Encoding is the single resolved 1-byte encoding used for the
// DFlash MLP weights. Production default is row-wise signed INT8 (7-bit
// mantissa) because E4M3 per-row scaling collapses drafter acceptance; E4M3
// remains available as a real opt-in for compatibility/benchmarking.
pub enum DFlashMlpFP8Encoding {
	int8
	e4m3
}

// dflash_mlp_fp8_encoding_from_cfg resolves the opt-in E4M3 encoding exactly
// once, when the drafter loads/quantizes its weights. Quantize and forward
// both read the stored DFlashMlpFP8Encoding field, never the environment, so
// config changes between load and forward (or graph capture and replay) cannot
// silently reinterpret already-encoded weights.
fn dflash_mlp_fp8_encoding_from_cfg(cfg DFlashConfig) DFlashMlpFP8Encoding {
	return if cfg.mlp_fp8_e4m3 { .e4m3 } else { .int8 }
}

pub struct DFlashDrafter {
pub mut:
	cfg               DFlashConfig
	manifest          manifest.ModelManifest
	active            bool
	loaded            bool
	gpu_ready         bool
	prob_deciles      control.ProbDeciles = control.new_prob_deciles()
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
	k_ring              []voidptr
	v_ring              []voidptr
	ring_slots          int
	ring_cap            int
	slot_valid_len      []int
	slot_ring_end       []int
	slot_mid_vocab_hits []u8
	banded_lm_active    bool
	// Reusable device scratch buffers
	scratch_ready                 bool
	scratch_bsz                   int
	tap_cap_rows                  int
	tap_buf                       voidptr
	ctx_proj_buf                  voidptr
	x_buf                         voidptr
	x_norm_buf                    voidptr
	x_norm_f16_buf                voidptr
	conv_dyn_buf                  voidptr
	conv_out_buf                  voidptr
	q_buf                         voidptr
	k_buf                         voidptr
	v_buf                         voidptr
	attn_out_buf                  voidptr
	mlp_gate_buf                  voidptr
	mlp_up_buf                    voidptr
	mlp_out_buf                   voidptr
	logits_f16_buf                voidptr
	logits_f32_buf                &f32 = unsafe { nil }
	sel_hidden_buf                voidptr
	d_in_pack                     &i32 = unsafe { nil }
	h_in_pack                     &i32 = unsafe { nil }
	d_root_tokens                 &i32 = unsafe { nil }
	d_slot_ids                    &i32 = unsafe { nil }
	d_ctx_lens                    &i32 = unsafe { nil }
	d_base_pos                    &i32 = unsafe { nil }
	d_ring_pos                    &i32 = unsafe { nil }
	d_out_pack                    voidptr
	h_out_pack                    voidptr
	out_pack_stride               int
	d_out_tokens                  &i32 = unsafe { nil }
	d_out_probs                   &f32 = unsafe { nil }
	d_out_sum_sq                  &f32 = unsafe { nil }
	h_out_tokens                  &i32 = unsafe { nil }
	h_out_probs                   &f32 = unsafe { nil }
	h_out_sum_sq                  &f32 = unsafe { nil }
	d_tree_pack                   voidptr
	h_tree_pack                   voidptr
	d_tree_tokens                 &i32 = unsafe { nil }
	d_tree_parents                &i32 = unsafe { nil }
	d_tree_scores                 &f32 = unsafe { nil }
	d_tree_count                  &int = unsafe { nil }
	h_tree_tokens                 &i32 = unsafe { nil }
	h_tree_parents                &i32 = unsafe { nil }
	h_tree_scores                 &f32 = unsafe { nil }
	h_tree_count                  &int = unsafe { nil }
	d_sel_scratch                 voidptr
	d_pres_ids                    &i32 = unsafe { nil }
	d_pres_count                  &i32 = unsafe { nil }
	d_pres_penalty                &f32 = unsafe { nil }
	h_pres_pack                   voidptr
	h_pres_ids                    &i32 = unsafe { nil }
	h_pres_count                  &i32 = unsafe { nil }
	h_pres_penalty                &f32 = unsafe { nil }
	pres_penalty_cleared          bool = true
	draft_short_vocab             int
	draft_vocab_map               &i32 = unsafe { nil }
	h_draft_vocab_map             []i32
	graph_chain                   [8][2]cuda.Graph
	graph_exec_chain              [8][2]cuda.GraphExec
	graph_chain_ready             [8][2]bool
	graph_chain_warmed            [8][2]bool
	graph_chain_failed            [8][2]bool
	graph_chain_short_vocab       [8][2]int
	graph_chain_mlp_fp8           [8][2]bool
	graph_chain_mlp_enc           [8][2]DFlashMlpFP8Encoding
	graph_chain_pres_pen          [8][2]bool
	graph_tree                    [2]cuda.Graph
	graph_exec_tree               [2]cuda.GraphExec
	graph_tree_ready              [2]bool
	graph_tree_warmed             [2]bool
	graph_tree_failed             [2]bool
	graph_tree_short_vocab        [2]int
	graph_tree_mlp_fp8            [2]bool
	graph_tree_mlp_enc            [2]DFlashMlpFP8Encoding
	graph_tree_pres_pen           [2]bool
	graph_tree_max_nodes          [2]int
	graph_tree_bf                 [2]int
	graph_fused_chain             [8][2]cuda.Graph
	graph_exec_fused_chain        [8][2]cuda.GraphExec
	graph_fused_chain_ok          [8][2]bool
	graph_fused_chain_warmed      [8][2]bool
	graph_fused_chain_failed      [8][2]bool
	graph_fused_chain_short_vocab [8][2]int
	graph_fused_chain_mlp_fp8     [8][2]bool
	graph_fused_chain_mlp_enc     [8][2]DFlashMlpFP8Encoding
	graph_fused_chain_pres_pen    [8][2]bool
	graph_fused_chain_prewarmed   [2]bool
	graph_append                  [8]cuda.Graph
	graph_exec_append             [8]cuda.GraphExec
	graph_append_ready            [8]bool
	graph_append_warmed           [8]bool
	graph_append_failed           [8]bool
	graph_append_slot_ptr         [8]voidptr
	graph_append_pos_ptr          [8]voidptr
	draft_sync_ev                 cuda.Event = unsafe { nil }
	mlp_fp8_enabled               bool
	mlp_fp8_encoding              DFlashMlpFP8Encoding
	mlp_fp8_encoding_resolved     bool
	mlp_fp8_weight_encoding       DFlashMlpFP8Encoding
	mlp_fp8_weights_quantized     bool
	confidence_thresh             f32  = 0.05
	block2_enabled                bool = true
	block2_thresh                 f32  = dflash_chain_block2_thresh
	tree_row_cost                 f32  = dflash_tree_row_cost
	target_layer_offset           int
	total_drafts                  u64
	total_block2_chains           u64
	trimmed_tokens                u64
	ctx_kv_appends                u64
	total_draft_us                f64
}

pub fn (mut d DFlashDrafter) load_gpu_weights(dry_run bool) ! {
	if !d.loaded || !d.active || d.gpu_ready || dry_run || !cuda.is_cuda_enabled() {
		return
	}
	mut fitq_file := fitq.FitqFile{}
	fitq_backed := manifest.fitq_manifest_is_fitq(&d.manifest)
	if fitq_backed {
		fitq_file = d.manifest.fitq_open() or {
			d.close()
			return error('dflash load_gpu_weights: FITQ open failed: ${err}')
		}
	}
	exlr8_backed := exlr8.exlr8_manifest_is_exlr8(&d.manifest)
	mut exlr8_session := exlr8.Exlr8DecodeSession{}
	if exlr8_backed {
		if fitq_backed {
			d.close()
			return error('dflash load_gpu_weights: manifest ${d.manifest.dir} is both FITQ and EXLR8; refusing ambiguous format')
		}
		exlr8_session = exlr8.exlr8_decode_session_open(d.manifest.dir, &d.manifest) or {
			d.close()
			return error('dflash load_gpu_weights: EXLR8 open failed: ${err}')
		}
	}
	for name, loc in d.manifest.tensor_index {
		if loc.meta.length == 0 {
			continue
		}
		raw := if exlr8_backed {
			dflash_drafter_exlr8_tensor_bytes(mut exlr8_session, name, loc) or {
				d.close()
				return error('dflash load_gpu_weights: failed reading ${name}: ${err}')
			}
		} else {
			dflash_drafter_tensor_bytes(&fitq_file, fitq_backed, name, loc) or {
				d.close()
				return error('dflash load_gpu_weights: failed reading ${name}: ${err}')
			}
		}
		if d.cfg.host_pinned_codebooks && is_selector_codebook_tensor(name) {
			hp := cuda.malloc_host_pinned(u64(raw.len)) or {
				d.close()
				return error('dflash load_gpu_weights: host_pinned alloc failed for ${name}: ${err}')
			}
			unsafe { sys.c_memcpy(hp, raw.data, u64(raw.len)) }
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
	if !d.mlp_fp8_encoding_resolved {
		d.set_mlp_fp8_encoding(dflash_mlp_fp8_encoding_from_cfg(d.cfg)) or {
			d.close()
			return err
		}
	}
	d.quantize_mlp_weights_fp8() or {
		d.close()
		return err
	}
	d.gpu_ready = true
}

fn check_manifest_req(index map[string]manifest.TensorLoc, label string, names []string, mut matched map[string]bool, mut missing []string) {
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
	if d.manifest.cfg.eos_token_id >= 0 {
		eos_res := d.resolve_eos_tokens([d.manifest.cfg.eos_token_id], []int{}, []string{})
		if eos_res.tier == 0 || eos_res.eos_ids.len == 0 {
			missing << 'eos_token_id'
		}
	}
	check_manifest_req(idx, 'fc', ['fc.weight', 'model.fc.weight'], mut matched, mut missing)
	check_manifest_req(idx, 'hidden_norm', ['hidden_norm.weight', 'model.hidden_norm.weight'], mut matched, mut missing)
	check_manifest_req(idx, 'norm', ['norm.weight', 'model.norm.weight'], mut matched, mut missing)
	check_manifest_req(idx, 'sel_proj', ['candidate_selector.hidden_projection.weight',
		'candidate_selector.proj.weight', 'candidate_selector.hidden_proj.weight'], mut matched, mut missing)
	check_manifest_req(idx, 'sel_pred_cb', ['candidate_selector.predecessor_codebook',
		'candidate_selector.pred_codebook.weight', 'candidate_selector.pred_codebook'], mut matched, mut missing)
	check_manifest_req(idx, 'sel_succ_cb', ['candidate_selector.successor_codebook',
		'candidate_selector.succ_codebook.weight', 'candidate_selector.succ_codebook'], mut matched, mut missing)
	for opt_name in ['embed_tokens.weight', 'model.embed_tokens.weight'] {
		if opt_name in idx {
			matched[opt_name] = true
		}
	}
	n_layers := if d.cfg.num_hidden_layers > 0 { d.cfg.num_hidden_layers } else { 5 }
	for li in 0 .. n_layers {
		p0 := 'layers.${li}'
		p1 := 'model.layers.${li}'
		check_manifest_req(idx, '${p0}.input_layernorm', [
			'${p0}.input_layernorm.weight',
			'${p1}.input_layernorm.weight',
		], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.post_attention_layernorm', [
			'${p0}.post_attention_layernorm.weight',
			'${p1}.post_attention_layernorm.weight',
		], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.self_attn.q_proj', [
			'${p0}.self_attn.q_proj.weight',
			'${p1}.self_attn.q_proj.weight',
		], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.self_attn.k_proj', [
			'${p0}.self_attn.k_proj.weight',
			'${p1}.self_attn.k_proj.weight',
		], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.self_attn.v_proj', [
			'${p0}.self_attn.v_proj.weight',
			'${p1}.self_attn.v_proj.weight',
		], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.self_attn.o_proj', [
			'${p0}.self_attn.o_proj.weight',
			'${p1}.self_attn.o_proj.weight',
		], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.self_attn.q_norm', [
			'${p0}.self_attn.q_norm.weight',
			'${p1}.self_attn.q_norm.weight',
		], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.self_attn.k_norm', [
			'${p0}.self_attn.k_norm.weight',
			'${p1}.self_attn.k_norm.weight',
		], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.attention_conv.base_kernel', [
			'${p0}.attention_conv.base_kernel',
			'${p1}.attention_conv.base_kernel',
		], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.attention_conv.kernel_projection', [
			'${p0}.attention_conv.kernel_projection.weight',
			'${p1}.attention_conv.kernel_projection.weight',
		], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.mlp_conv.base_kernel', [
			'${p0}.mlp_conv.base_kernel',
			'${p1}.mlp_conv.base_kernel',
		], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.mlp_conv.kernel_projection', [
			'${p0}.mlp_conv.kernel_projection.weight',
			'${p1}.mlp_conv.kernel_projection.weight',
		], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.mlp.gate_proj', ['${p0}.mlp.gate_proj.weight',
			'${p1}.mlp.gate_proj.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.mlp.up_proj', ['${p0}.mlp.up_proj.weight',
			'${p1}.mlp.up_proj.weight'], mut matched, mut missing)
		check_manifest_req(idx, '${p0}.mlp.down_proj', ['${p0}.mlp.down_proj.weight',
			'${p1}.mlp.down_proj.weight'], mut matched, mut missing)
	}
	if missing.len > 0 {
		return error('dflash validate_manifest_bindings: missing required tensors: ${missing.join(', ')}')
	}
	mut unbound := []string{}
	for name, _ in d.manifest.tensor_index {
		if name !in matched {
			unbound << name
		}
	}
	if unbound.len > 0 {
		unbound.sort()
		return error('dflash validate_manifest_bindings: unbound/unknown tensors: ${unbound.join(', ')}')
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
			input_layernorm_w:          d.lookup_weight([
				'${p0}.input_layernorm.weight',
				'${p1}.input_layernorm.weight',
			])
			post_attention_layernorm_w: d.lookup_weight([
				'${p0}.post_attention_layernorm.weight',
				'${p1}.post_attention_layernorm.weight',
			])
			q_proj_w:                   d.lookup_weight([
				'${p0}.self_attn.q_proj.weight',
				'${p1}.self_attn.q_proj.weight',
			])
			k_proj_w:                   d.lookup_weight([
				'${p0}.self_attn.k_proj.weight',
				'${p1}.self_attn.k_proj.weight',
			])
			v_proj_w:                   d.lookup_weight([
				'${p0}.self_attn.v_proj.weight',
				'${p1}.self_attn.v_proj.weight',
			])
			o_proj_w:                   d.lookup_weight([
				'${p0}.self_attn.o_proj.weight',
				'${p1}.self_attn.o_proj.weight',
			])
			q_norm_w:                   d.lookup_weight([
				'${p0}.self_attn.q_norm.weight',
				'${p1}.self_attn.q_norm.weight',
			])
			k_norm_w:                   d.lookup_weight([
				'${p0}.self_attn.k_norm.weight',
				'${p1}.self_attn.k_norm.weight',
			])
			attn_conv_base_w:           d.lookup_weight([
				'${p0}.attention_conv.base_kernel',
				'${p1}.attention_conv.base_kernel',
				'${p0}.dynamic_conv.base_kernel',
			])
			attn_conv_proj_w:           d.lookup_weight([
				'${p0}.attention_conv.kernel_projection.weight',
				'${p1}.attention_conv.kernel_projection.weight',
				'${p0}.dynamic_conv.dyn_proj.weight',
			])
			mlp_conv_base_w:            d.lookup_weight(['${p0}.mlp_conv.base_kernel',
				'${p1}.mlp_conv.base_kernel'])
			mlp_conv_proj_w:            d.lookup_weight([
				'${p0}.mlp_conv.kernel_projection.weight',
				'${p1}.mlp_conv.kernel_projection.weight',
			])
			gate_proj_w:                d.lookup_weight(['${p0}.mlp.gate_proj.weight',
				'${p1}.mlp.gate_proj.weight'])
			up_proj_w:                  d.lookup_weight(['${p0}.mlp.up_proj.weight',
				'${p1}.mlp.up_proj.weight'])
			down_proj_w:                d.lookup_weight(['${p0}.mlp.down_proj.weight',
				'${p1}.mlp.down_proj.weight'])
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
	d.invalidate_captured_graphs_before_free()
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
		rc_km := cuda.memset_async(kr, 0, ring_layer_bytes, cuda.Stream(unsafe { nil }))
		if rc_km != 0 {
			cuda.free_device(kr)
			cuda.free_device(vr)
			d.free_runtime_buffers()
			return error('dflash_drafter: ensure_runtime_buffers k_ring memset_async failed: rc=${rc_km}')
		}
		rc_vm := cuda.memset_async(vr, 0, ring_layer_bytes, cuda.Stream(unsafe { nil }))
		if rc_vm != 0 {
			cuda.free_device(kr)
			cuda.free_device(vr)
			d.free_runtime_buffers()
			return error('dflash_drafter: ensure_runtime_buffers v_ring memset_async failed: rc=${rc_vm}')
		}
		d.k_ring << kr
		d.v_ring << vr
	}
	d.ring_slots = eff_slots
	d.ring_cap = ring_cap
	d.slot_valid_len = []int{len: eff_slots}
	d.slot_ring_end = []int{len: eff_slots}
	d.slot_mid_vocab_hits = []u8{len: eff_slots}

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
	n_kv_layers := u64(if d.layers.len > 0 { d.layers.len } else { 1 })
	d.k_buf = cuda.malloc_device(n_kv_layers * ctx_rows * kv_dim * 2)!
	d.v_buf = cuda.malloc_device(n_kv_layers * ctx_rows * kv_dim * 2)!
	d.attn_out_buf = cuda.malloc_device(tot_rows * q_dim * 2)!
	d.mlp_gate_buf = cuda.malloc_device(tot_rows * inter * 2)!
	d.mlp_up_buf = cuda.malloc_device(tot_rows * inter * 2)!
	d.mlp_out_buf = cuda.malloc_device(tot_rows * h * 2)!
	d.logits_f16_buf = cuda.malloc_device(tot_rows * vocab * 2)!
	d.logits_f32_buf = &f32(cuda.malloc_device(tot_rows * vocab * 4)!)
	d.sel_hidden_buf = cuda.malloc_device(tot_rows * sel_rank * 2)!
	d.d_in_pack = &i32(cuda.malloc_device(u64(eff_bsz) * 20)!)
	d.h_in_pack = &i32(cuda.malloc_host_pinned(u64(eff_bsz) * 20)!)
	d.d_root_tokens = d.d_in_pack
	d.d_slot_ids = unsafe { &i32(u64(d.d_in_pack) + u64(eff_bsz) * 4) }
	d.d_ctx_lens = unsafe { &i32(u64(d.d_in_pack) + u64(eff_bsz) * 8) }
	d.d_base_pos = unsafe { &i32(u64(d.d_in_pack) + u64(eff_bsz) * 12) }
	d.d_ring_pos = unsafe { &i32(u64(d.d_in_pack) + u64(eff_bsz) * 16) }
	d.d_out_pack = cuda.malloc_device(tot_rows * 12)!
	d.h_out_pack = cuda.malloc_host_pinned(tot_rows * 12)!
	d.out_pack_stride = int(tot_rows)
	d.d_out_tokens = &i32(d.d_out_pack)
	d.d_out_probs = unsafe { &f32(u64(d.d_out_pack) + tot_rows * 4) }
	d.d_out_sum_sq = unsafe { &f32(u64(d.d_out_pack) + tot_rows * 8) }
	d.h_out_tokens = &i32(d.h_out_pack)
	d.h_out_probs = unsafe { &f32(u64(d.h_out_pack) + tot_rows * 4) }
	d.h_out_sum_sq = unsafe { &f32(u64(d.h_out_pack) + tot_rows * 8) }
	d.d_tree_pack = cuda.malloc_device(49 * 4)!
	d.h_tree_pack = cuda.malloc_host_pinned(49 * 4)!
	d.d_tree_tokens = &i32(d.d_tree_pack)
	d.d_tree_parents = unsafe { &i32(u64(d.d_tree_pack) + 16 * 4) }
	d.d_tree_scores = unsafe { &f32(u64(d.d_tree_pack) + 32 * 4) }
	d.d_tree_count = unsafe { &int(u64(d.d_tree_pack) + 48 * 4) }
	d.h_tree_tokens = &i32(d.h_tree_pack)
	d.h_tree_parents = unsafe { &i32(u64(d.h_tree_pack) + 16 * 4) }
	d.h_tree_scores = unsafe { &f32(u64(d.h_tree_pack) + 32 * 4) }
	d.h_tree_count = unsafe { &int(u64(d.h_tree_pack) + 48 * 4) }
	n_draft := if bs > 1 { bs - 1 } else { u64(1) }
	d.d_sel_scratch = cuda.malloc_device(u64(eff_bsz) * n_draft * 32 * 288)!
	d.d_pres_ids = &i32(cuda.malloc_device(4096 * 4)!)
	d.d_pres_count = &i32(cuda.malloc_device(4)!)
	d.d_pres_penalty = &f32(cuda.malloc_device(4)!)
	d.h_pres_pack = cuda.malloc_host_pinned((4096 + 2) * 4)!
	d.h_pres_ids = &i32(d.h_pres_pack)
	d.h_pres_count = unsafe { &i32(u64(d.h_pres_pack) + 4096 * 4) }
	d.h_pres_penalty = unsafe { &f32(u64(d.h_pres_pack) + 4097 * 4) }
	rc_pc := cuda.memset_async(voidptr(d.d_pres_count), 0, 4, cuda.Stream(unsafe { nil }))
	if rc_pc != 0 {
		d.free_runtime_buffers()
		return error('dflash_drafter: ensure_runtime_buffers d_pres_count memset_async failed: rc=${rc_pc}')
	}
	rc_pp := cuda.memset_async(voidptr(d.d_pres_penalty), 0, 4, cuda.Stream(unsafe { nil }))
	if rc_pp != 0 {
		d.free_runtime_buffers()
		return error('dflash_drafter: ensure_runtime_buffers d_pres_penalty memset_async failed: rc=${rc_pp}')
	}
	rc_sk := cuda.dflash2_prealloc_splitk_scratch(eff_bsz, int(bs), d.cfg.num_attention_heads, d.cfg.head_dim,
		ring_cap, cuda.Stream(unsafe { nil }))
	if rc_sk != 0 {
		d.free_runtime_buffers()
		return error('dflash_drafter: dflash2_prealloc_splitk_scratch failed: rc=${rc_sk}')
	}
	d.pres_penalty_cleared = true
	d.scratch_bsz = eff_bsz
	d.tap_cap_rows = int(ctx_rows)
	d.scratch_ready = true
}

fn (mut d DFlashDrafter) invalidate_captured_graphs_before_free() {
	mut has_graphs := false
	for i in 0 .. dflash_max_batch {
		for bi in 0 .. 2 {
			if d.graph_chain[i][bi] != unsafe { nil } || d.graph_exec_chain[i][bi] != unsafe { nil } {
				has_graphs = true
			}
		}
	}
	for bi in 0 .. 2 {
		if d.graph_tree[bi] != unsafe { nil } || d.graph_exec_tree[bi] != unsafe { nil } {
			has_graphs = true
		}
	}
	for i in 0 .. 8 {
		if d.graph_append[i] != unsafe { nil } || d.graph_exec_append[i] != unsafe { nil } {
			has_graphs = true
		}
		for bi in 0 .. 2 {
			if d.graph_fused_chain[i][bi] != unsafe { nil }
				|| d.graph_exec_fused_chain[i][bi] != unsafe { nil } {
				has_graphs = true
			}
		}
	}
	if has_graphs && cuda.is_cuda_enabled() {
		rc_sync := cuda.device_synchronize()
		if rc_sync != 0 {
			eprintln('[dflash_drafter] WARN: device_synchronize before graph destroy failed: rc=${rc_sync}')
		}
	}
	for i in 0 .. dflash_max_batch {
		for bi in 0 .. 2 {
			if d.graph_chain[i][bi] != unsafe { nil } || d.graph_exec_chain[i][bi] != unsafe { nil } {
				cuda.graph_destroy_pair(d.graph_chain[i][bi], d.graph_exec_chain[i][bi])
				d.graph_chain[i][bi], d.graph_exec_chain[i][bi] = unsafe { nil }, unsafe { nil }
			}
			d.graph_chain_ready[i][bi], d.graph_chain_warmed[i][bi], d.graph_chain_failed[i][bi] = false, false, false
			d.graph_chain_short_vocab[i][bi], d.graph_chain_mlp_fp8[i][bi], d.graph_chain_pres_pen[i][bi] = 0, false, false
			d.graph_chain_mlp_enc[i][bi] = .int8
		}
	}
	for bi in 0 .. 2 {
		if d.graph_tree[bi] != unsafe { nil } || d.graph_exec_tree[bi] != unsafe { nil } {
			cuda.graph_destroy_pair(d.graph_tree[bi], d.graph_exec_tree[bi])
			d.graph_tree[bi], d.graph_exec_tree[bi] = unsafe { nil }, unsafe { nil }
		}
		d.graph_tree_ready[bi], d.graph_tree_warmed[bi], d.graph_tree_failed[bi] = false, false, false
		d.graph_tree_max_nodes[bi], d.graph_tree_bf[bi] = 0, 0
		d.graph_tree_short_vocab[bi], d.graph_tree_mlp_fp8[bi], d.graph_tree_pres_pen[bi] = 0, false, false
		d.graph_tree_mlp_enc[bi] = .int8
	}
	d.invalidate_append_graphs()
}

fn (mut d DFlashDrafter) free_runtime_buffers() {
	d.invalidate_captured_graphs_before_free()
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
		ptrs := [d.tap_buf, d.ctx_proj_buf, d.x_buf, d.x_norm_buf, d.x_norm_f16_buf, d.conv_dyn_buf,
			d.conv_out_buf, d.q_buf, d.k_buf, d.v_buf, d.attn_out_buf, d.mlp_gate_buf, d.mlp_up_buf,
			d.mlp_out_buf, d.logits_f16_buf, voidptr(d.logits_f32_buf), d.sel_hidden_buf,
			voidptr(d.d_in_pack), d.d_out_pack, d.d_tree_pack, d.d_sel_scratch, voidptr(d.d_pres_ids),
			voidptr(d.d_pres_count), voidptr(d.d_pres_penalty)]
		for p in ptrs {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		hptrs := [voidptr(d.h_in_pack), d.h_out_pack, d.h_tree_pack, d.h_pres_pack]
		for p in hptrs {
			if p != unsafe { nil } {
				cuda.free_host_pinned(p)
			}
		}
		if d.draft_sync_ev != unsafe { nil } {
			cuda.event_destroy(d.draft_sync_ev)
			d.draft_sync_ev = unsafe { nil }
		}
	}
	d.k_ring.clear()
	d.v_ring.clear()
	d.ring_slots, d.ring_cap, d.scratch_bsz, d.tap_cap_rows, d.scratch_ready = 0, 0, 0, 0, false
	d.tap_buf, d.ctx_proj_buf, d.x_buf, d.x_norm_buf = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.x_norm_f16_buf, d.conv_dyn_buf, d.conv_out_buf, d.q_buf = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.k_buf, d.v_buf, d.attn_out_buf, d.mlp_gate_buf = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.mlp_up_buf, d.mlp_out_buf, d.logits_f16_buf, d.logits_f32_buf = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.sel_hidden_buf, d.d_in_pack, d.h_in_pack, d.d_root_tokens = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.d_slot_ids, d.d_ctx_lens, d.d_base_pos, d.d_ring_pos = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.d_out_pack, d.h_out_pack, d.out_pack_stride = unsafe { nil }, unsafe { nil }, 0
	d.d_out_tokens, d.d_out_probs, d.d_out_sum_sq = unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.h_out_tokens, d.h_out_probs, d.h_out_sum_sq = unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.d_tree_pack, d.h_tree_pack = unsafe { nil }, unsafe { nil }
	d.d_tree_tokens, d.d_tree_parents, d.d_tree_scores, d.d_tree_count, d.d_sel_scratch = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.h_tree_tokens, d.h_tree_parents, d.h_tree_scores, d.h_tree_count = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.d_pres_ids, d.d_pres_count, d.d_pres_penalty = unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.h_pres_pack, d.h_pres_ids, d.h_pres_count, d.h_pres_penalty = unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }
	d.pres_penalty_cleared = true
}

fn (mut d DFlashDrafter) invalidate_append_graphs() {
	for i in 0 .. 8 {
		if d.graph_append[i] != unsafe { nil } || d.graph_exec_append[i] != unsafe { nil } {
			cuda.graph_destroy_pair(d.graph_append[i], d.graph_exec_append[i])
			d.graph_append[i], d.graph_exec_append[i] = unsafe { nil }, unsafe { nil }
		}
		d.graph_append_ready[i], d.graph_append_warmed[i], d.graph_append_failed[i] = false, false, false
		d.graph_append_slot_ptr[i], d.graph_append_pos_ptr[i] = unsafe { nil }, unsafe { nil }
		for bi in 0 .. 2 {
			if d.graph_fused_chain[i][bi] != unsafe { nil } || d.graph_exec_fused_chain[i][bi] != unsafe { nil } {
				cuda.graph_destroy_pair(d.graph_fused_chain[i][bi], d.graph_exec_fused_chain[i][bi])
				d.graph_fused_chain[i][bi], d.graph_exec_fused_chain[i][bi] = unsafe { nil }, unsafe { nil }
			}
			d.graph_fused_chain_ok[i][bi], d.graph_fused_chain_warmed[i][bi], d.graph_fused_chain_failed[i][bi] = false, false, false
			d.graph_fused_chain_short_vocab[i][bi], d.graph_fused_chain_mlp_fp8[i][bi], d.graph_fused_chain_pres_pen[i][bi] = 0, false, false
			d.graph_fused_chain_mlp_enc[i][bi] = .int8
		}
	}
	d.graph_fused_chain_prewarmed[0], d.graph_fused_chain_prewarmed[1] = false, false
}

pub fn (mut d DFlashDrafter) reset_dflash2_slot_meta(slot int) {
	if slot < 0 {
		return
	}
	if slot < d.slot_valid_len.len {
		d.slot_valid_len[slot] = 0
	}
	if slot < d.slot_ring_end.len {
		d.slot_ring_end[slot] = 0
	}
	if slot < d.slot_mid_vocab_hits.len {
		d.slot_mid_vocab_hits[slot] = 0
	}
}

pub fn (mut d DFlashDrafter) note_mid_vocab(slot int, tok u32) {
	max_slots := if d.ring_slots > 0 { d.ring_slots } else { 1024 }
	if slot < 0 || slot >= max_slots {
		return
	}
	for d.slot_mid_vocab_hits.len <= slot {
		if d.slot_mid_vocab_hits.len < max_slots {
			d.slot_mid_vocab_hits << 0
		} else {
			break
		}
	}
	mut h := d.slot_mid_vocab_hits[slot]
	if tok >= u32(dflash_banded_band0_end) && tok < u32(dflash_banded_band1_start) {
		h = if h + 2 > 8 { u8(8) } else { h + 2 }
	} else if h > 0 {
		h -= 1
	}
	d.slot_mid_vocab_hits[slot] = h
}

pub fn (d &DFlashDrafter) is_banded_lm_active(slot_ids []i32) bool {
	for s in slot_ids {
		si := int(s)
		if si >= 0 && si < d.slot_mid_vocab_hits.len && d.slot_mid_vocab_hits[si] >= 2 {
			return false
		}
	}
	return true
}

pub fn (mut d DFlashDrafter) note_ring_append(slot int, start_pos int, n_new int) {
	max_slots := if d.ring_slots > 0 { d.ring_slots } else { 1024 }
	if slot < 0 || slot >= max_slots || n_new <= 0 {
		return
	}
	for d.slot_valid_len.len <= slot {
		if d.slot_valid_len.len < max_slots {
			d.slot_valid_len << 0
		} else {
			break
		}
		if d.slot_ring_end.len < max_slots {
			d.slot_ring_end << 0
		}
	}
	cap := if d.ring_cap > 0 {
		d.ring_cap
	} else if d.cfg.sliding_window > 0 {
		d.cfg.sliding_window
	} else {
		2048
	}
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
	cap := if d.ring_cap > 0 {
		d.ring_cap
	} else if d.cfg.sliding_window > 0 {
		d.cfg.sliding_window
	} else {
		2048
	}
	if pos0 == end_p {
		return contracts.clamp_dflash2_eff_ctx(req_ctx, v, cap)
	}
	if pos0 < end_p && pos0 > end_p - v {
		avail := pos0 - (end_p - v)
		return contracts.clamp_dflash2_eff_ctx(req_ctx, avail, cap)
	}
	return 0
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
			rc_km := cuda.memset_async(unsafe { voidptr(u64(d.k_ring[li]) + slot_off) }, 0,
				slot_bytes, stream)
			if rc_km != 0 {
				eprintln('[dflash_drafter] reset_dflash2_slot(slot=${slot}, layer=${li}) k_ring memset_async failed: rc=${rc_km}')
			}
		}
		if li < d.v_ring.len && d.v_ring[li] != unsafe { nil } {
			rc_vm := cuda.memset_async(unsafe { voidptr(u64(d.v_ring[li]) + slot_off) }, 0,
				slot_bytes, stream)
			if rc_vm != 0 {
				eprintln('[dflash_drafter] reset_dflash2_slot(slot=${slot}, layer=${li}) v_ring memset_async failed: rc=${rc_vm}')
			}
		}
	}
}

// capture_target_tap extracts the target hidden state into the drafter's tap buffer
// when layer_idx is in cfg.target_layer_ids (O(1) fast skip otherwise).
pub fn (mut d DFlashDrafter) capture_target_tap(streams_f32 &f32, hidden_f16 voidptr, bsz int, rows int, num_streams int, hidden_dim int, layer_idx int, stream cuda.Stream) !bool {
	if !d.active || !d.gpu_ready {
		return false
	}
	tap_slot := d.target_layer_slot[layer_idx - d.target_layer_offset] or { return false }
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

fn (mut d DFlashDrafter) append_context_kv_eager(slot_ids &i32, ring_pos &i32, bsz int, eff_new int, stream cuda.Stream) ! {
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
	mut k_ws := []voidptr{cap: d.layers.len}
	mut v_ws := []voidptr{cap: d.layers.len}
	mut k_outs := []voidptr{cap: d.layers.len}
	mut v_outs := []voidptr{cap: d.layers.len}
	mut k_rings := []voidptr{cap: d.layers.len}
	mut v_rings := []voidptr{cap: d.layers.len}
	mut k_norm_ws := []voidptr{cap: d.layers.len}
	layer_stride := u64(total_rows) * u64(kv_dim) * 2
	for li, lw in d.layers {
		if li >= d.k_ring.len || li >= d.v_ring.len {
			break
		}
		if lw.k_proj_w == unsafe { nil } || lw.v_proj_w == unsafe { nil } {
			continue
		}
		idx := u64(k_ws.len)
		k_ws << lw.k_proj_w
		v_ws << lw.v_proj_w
		k_outs << unsafe { voidptr(u64(d.k_buf) + idx * layer_stride) }
		v_outs << unsafe { voidptr(u64(d.v_buf) + idx * layer_stride) }
		k_rings << d.k_ring[li]
		v_rings << d.v_ring[li]
		k_norm_ws << lw.k_norm_w
	}
	if k_ws.len > 0 && k_ws.len <= 8 {
		rc_kv := cuda.gemv_dense_bf16_batched_kv_proj(d.ctx_proj_buf, &k_ws[0], &v_ws[0],
			&k_outs[0], &v_outs[0], i32(k_ws.len), total_rows, h, kv_dim, stream)
		if rc_kv != 0 {
			return error('dflash append_context_kv batched_kv_proj failed: rc=${rc_kv}')
		}
		rc_app := cuda.dflash2_kv_ring_append_multi_bf16(&k_outs[0], &v_outs[0], &k_rings[0],
			&v_rings[0], &k_norm_ws[0], k_ws.len, slot_ids, ring_pos, bsz, eff_new,
			d.cfg.num_key_value_heads, d.cfg.head_dim, d.ring_cap, d.cfg.rope_theta,
			d.cfg.rms_norm_eps, stream)
		if rc_app != 0 {
			return error('dflash2_kv_ring_append_multi_bf16 failed: rc=${rc_app}')
		}
	} else if k_ws.len > 8 {
		for idx in 0 .. k_ws.len {
			rc_k := cuda.gemv_dense(d.ctx_proj_buf, k_ws[idx], k_outs[idx], total_rows, h,
				kv_dim, 1, stream)
			if rc_k != 0 {
				return error('dflash append_context_kv layer ${idx} k_proj failed: rc=${rc_k}')
			}
			rc_v := cuda.gemv_dense(d.ctx_proj_buf, v_ws[idx], v_outs[idx], total_rows, h,
				kv_dim, 1, stream)
			if rc_v != 0 {
				return error('dflash append_context_kv layer ${idx} v_proj failed: rc=${rc_v}')
			}
			rc_app := cuda.dflash2_kv_ring_append_bf16(k_outs[idx], v_outs[idx], k_rings[idx],
				v_rings[idx], k_norm_ws[idx], slot_ids, ring_pos, bsz, eff_new,
				d.cfg.num_key_value_heads, d.cfg.head_dim, d.ring_cap, d.cfg.rope_theta,
				d.cfg.rms_norm_eps, stream)
			if rc_app != 0 {
				return error('dflash2_kv_ring_append_bf16(layer=${idx}) failed: rc=${rc_app}')
			}
		}
	}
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
	can_graph := bsz == 1 && eff_new >= 1 && eff_new <= 8 && cuda.is_cuda_enabled() && !d.graph_append_failed[eff_new - 1]
	if can_graph {
		idx := eff_new - 1
		if d.graph_append_ready[idx] && d.graph_exec_append[idx] != unsafe { nil }
			&& d.graph_append_slot_ptr[idx] == voidptr(slot_ids)
			&& d.graph_append_pos_ptr[idx] == voidptr(ring_pos) {
			rc := cuda.graph_launch(d.graph_exec_append[idx], stream)
			if rc != 0 {
				return error('dflash2 append_kv(n=${eff_new}) cudaGraphLaunch failed: rc=${rc}')
			}
		} else {
			if d.graph_append_ready[idx] {
				if d.graph_append[idx] != unsafe { nil } || d.graph_exec_append[idx] != unsafe { nil } {
					cuda.graph_destroy_pair(d.graph_append[idx], d.graph_exec_append[idx])
					d.graph_append[idx], d.graph_exec_append[idx] = unsafe { nil }, unsafe { nil }
				}
				d.graph_append_ready[idx] = false
			}
			if !d.graph_append_warmed[idx] {
				d.append_context_kv_eager(slot_ids, ring_pos, bsz, eff_new, stream)!
				d.graph_append_warmed[idx] = true
			} else {
				rc_sync := cuda.stream_synchronize(stream)
				if rc_sync != 0 {
					return error('dflash_drafter: append_context_kv stream_synchronize failed: rc=${rc_sync}')
				}
				rc_bc := cuda.stream_begin_capture(stream)
				if rc_bc != 0 {
					eprintln('[dflash] append_kv(n=${eff_new}) CUDA graph begin_capture failed: rc=${rc_bc}; falling back to eager')
					d.graph_append_failed[idx] = true
					d.append_context_kv_eager(slot_ids, ring_pos, bsz, eff_new, stream)!
				} else {
					mut cap_err := ''
					d.append_context_kv_eager(slot_ids, ring_pos, bsz, eff_new, stream) or {
						cap_err = err.msg()
					}
					mut gr, mut ex := cuda.Graph(unsafe { nil }), cuda.GraphExec(unsafe { nil })
					rc_ec := cuda.stream_end_capture_and_instantiate(stream, &gr, &ex)
					if cap_err.len > 0 || rc_ec != 0 || ex == unsafe { nil } {
						if gr != unsafe { nil } || ex != unsafe { nil } {
							cuda.graph_destroy_pair(gr, ex)
						}
						eprintln('[dflash] append_kv(n=${eff_new}) CUDA graph capture failed (rc_ec=${rc_ec}, err=${cap_err}); falling back to eager')
						d.graph_append_failed[idx] = true
						d.append_context_kv_eager(slot_ids, ring_pos, bsz, eff_new, stream)!
					} else {
						d.graph_append[idx] = gr
						d.graph_exec_append[idx] = ex
						d.graph_append_ready[idx] = true
						d.graph_append_slot_ptr[idx] = voidptr(slot_ids)
						d.graph_append_pos_ptr[idx] = voidptr(ring_pos)
						rc_gl := cuda.graph_launch(ex, stream)
						if rc_gl != 0 {
							return error('dflash2 append_kv(n=${eff_new}) cudaGraphLaunch(first) failed: rc=${rc_gl}')
						}
					}
				}
			}
		}
	} else {
		d.append_context_kv_eager(slot_ids, ring_pos, bsz, eff_new, stream)!
	}
	d.ctx_kv_appends += u64(bsz * eff_new)
}

pub fn (mut d DFlashDrafter) run_backbone_gpu(bsz int, embed_w voidptr, lm_head_fn fn (voidptr, voidptr, int) !, skip_root_row bool, cast_f32 bool, stream cuda.Stream) ! {
	if d.mlp_fp8_enabled && d.mlp_fp8_weights_quantized
		&& d.mlp_fp8_encoding != d.mlp_fp8_weight_encoding {
		return error('dflash: MLP fp8 forward encoding ${d.mlp_fp8_encoding} does not match quantized weight encoding ${d.mlp_fp8_weight_encoding}')
	}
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
	mut next_norm_done := false
	for li, lw in d.layers {
		if next_norm_done {
			next_norm_done = false
		} else if lw.input_layernorm_w != unsafe { nil } {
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
			if rc_ra != 0 {
				return error('dflash layer ${li} residual_add_bf16 failed: rc=${rc_ra}')
			}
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
		if has_attn_conv && lw.post_attention_layernorm_w != unsafe { nil } {
			rc_f := cuda.dflash2_dynamic_conv_res_rmsnorm_bf16(d.mlp_out_buf, lw.attn_conv_base_w,
				d.conv_dyn_buf, d.x_buf, lw.post_attention_layernorm_w, d.x_norm_buf, bsz, bs,
				d.cfg.hidden_size, d.cfg.conv_group_size, d.cfg.conv_kernel_size, 1,
				d.cfg.rms_norm_eps, stream)
			if rc_f != 0 {
				return error('dflash2_dynamic_conv_res_rmsnorm_bf16(attn_out, layer=${li}) failed: rc=${rc_f}')
			}
		} else {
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
			if d.mlp_fp8_enabled && lw.gate_proj_fp8 != unsafe { nil } && lw.up_proj_fp8 != unsafe { nil }
				&& lw.down_proj_fp8 != unsafe { nil } {
				if d.mlp_fp8_encoding == .e4m3 {
					rc_gu := cuda.gemv_dense_bf16_fp8_gate_up_swiglu(mlp_in, lw.gate_proj_fp8,
						lw.gate_proj_sc, lw.up_proj_fp8, lw.up_proj_sc, d.mlp_gate_buf, total_rows,
						h, inter, stream)
					if rc_gu != 0 {
						return error('dflash layer ${li} e4m3 gate_up_swiglu failed: rc=${rc_gu}')
					}
					rc_d := cuda.gemv_dense_bf16_fp8(d.mlp_gate_buf, lw.down_proj_fp8, lw.down_proj_sc,
						d.mlp_out_buf, total_rows, inter, h, stream)
					if rc_d != 0 {
						return error('dflash layer ${li} e4m3 down_proj failed: rc=${rc_d}')
					}
				} else {
					rc_gu := cuda.gemv_dense_bf16_int8_gate_up_swiglu(mlp_in, lw.gate_proj_fp8,
						lw.gate_proj_sc, lw.up_proj_fp8, lw.up_proj_sc, d.mlp_gate_buf, total_rows,
						h, inter, stream)
					if rc_gu != 0 {
						return error('dflash layer ${li} int8 gate_up_swiglu failed: rc=${rc_gu}')
					}
					rc_d := cuda.gemv_dense_bf16_int8(d.mlp_gate_buf, lw.down_proj_fp8, lw.down_proj_sc,
						d.mlp_out_buf, total_rows, inter, h, stream)
					if rc_d != 0 {
						return error('dflash layer ${li} int8 down_proj failed: rc=${rc_d}')
					}
				}
			} else {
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
			}
			next_norm_w := if li + 1 < d.layers.len {
				d.layers[li + 1].input_layernorm_w
			} else {
				d.norm_w
			}
			if has_mlp_conv && next_norm_w != unsafe { nil } {
				rc_mf := cuda.dflash2_dynamic_conv_res_rmsnorm_bf16(d.mlp_out_buf, lw.mlp_conv_base_w,
					d.conv_dyn_buf, d.x_buf, next_norm_w, d.x_norm_buf, bsz, bs, d.cfg.hidden_size,
					d.cfg.conv_group_size, d.cfg.conv_kernel_size, 1, d.cfg.rms_norm_eps, stream)
				if rc_mf != 0 {
					return error('dflash2_dynamic_conv_res_rmsnorm_bf16(mlp_out, layer=${li}) failed: rc=${rc_mf}')
				}
				pending_res = unsafe { nil }
				next_norm_done = true
			} else {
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
	}
	if !next_norm_done {
		skip_final_root := skip_root_row && bsz == 1 && bs > 1 && d.sel_proj_w == unsafe { nil }
		final_off := if skip_final_root { u64(h) * 2 } else { u64(0) }
		final_rows := if skip_final_root { total_rows - 1 } else { total_rows }
		if d.norm_w != unsafe { nil } {
			rc_fn := if pending_res != unsafe { nil } {
				cuda.rmsnorm_f16(unsafe { voidptr(u64(pending_res) + final_off) }, d.norm_w,
					unsafe { voidptr(u64(d.x_buf) + final_off) },
					unsafe { voidptr(u64(d.x_norm_buf) + final_off) }, final_rows, h,
					d.cfg.rms_norm_eps, 1, 2, stream)
			} else {
				cuda.rmsnorm_f16(unsafe { voidptr(u64(d.x_buf) + final_off) }, d.norm_w,
					unsafe { nil }, unsafe { voidptr(u64(d.x_norm_buf) + final_off) }, final_rows, h,
					d.cfg.rms_norm_eps, 0, 2, stream)
			}
			if rc_fn != 0 { return error('dflash final norm failed: rc=${rc_fn}') }
		} else if pending_res != unsafe { nil } {
			rc_ra := cuda.dflash2_residual_add_bf16(unsafe { voidptr(u64(d.x_buf) + final_off) },
				unsafe { voidptr(u64(pending_res) + final_off) }, final_rows * h, stream)
			if rc_ra != 0 { return error('dflash final residual_add_bf16 failed: rc=${rc_ra}') }
		}
	}
	if d.sel_proj_w != unsafe { nil } {
		rc_sp := cuda.gemv_dense(d.x_norm_buf, d.sel_proj_w, d.sel_hidden_buf, total_rows, h,
			i32(d.cfg.selector_rank), 1, stream)
		if rc_sp != 0 { return error('dflash selector proj failed: rc=${rc_sp}') }
	}
	if skip_root_row && bsz == 1 && bs > 1 {
		row_off := u64(h) * 2
		if d.banded_lm_active {
			lm_head_fn(unsafe { voidptr(u64(d.x_norm_buf) + row_off) }, d.logits_f16_buf, bs - 1)!
		} else {
			rc_b2h := cuda.dflash2_cast_bf16_to_f16(unsafe { voidptr(u64(d.x_norm_buf) + row_off) },
				unsafe { voidptr(u64(d.x_norm_f16_buf) + row_off) }, (total_rows - 1) * h, stream)
			if rc_b2h != 0 { return error('dflash cast_bf16_to_f16 failed: rc=${rc_b2h}') }
			lm_head_fn(unsafe { voidptr(u64(d.x_norm_f16_buf) + row_off) }, d.logits_f16_buf, bs - 1)!
		}
	} else {
		if d.banded_lm_active {
			lm_head_fn(d.x_norm_buf, d.logits_f16_buf, int(total_rows))!
		} else {
			rc_b2h := cuda.dflash2_cast_bf16_to_f16(d.x_norm_buf, d.x_norm_f16_buf, total_rows * h, stream)
			if rc_b2h != 0 { return error('dflash cast_bf16_to_f16 failed: rc=${rc_b2h}') }
			lm_head_fn(d.x_norm_f16_buf, d.logits_f16_buf, int(total_rows))!
		}
	}
	if cast_f32 {
		eff_vocab := if d.draft_short_vocab > 0 && d.draft_vocab_map != unsafe { nil } {
			d.draft_short_vocab
		} else {
			d.cfg.vocab_size
		}
		rc_c := cuda.cast_f16_to_f32(d.logits_f16_buf, d.logits_f32_buf,
			total_rows * i32(eff_vocab), stream)
		if rc_c != 0 {
			return error('dflash logits cast failed: rc=${rc_c}')
		}
	}
}
