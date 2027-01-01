// Zero-payload safetensors header accounting, cuobjdump parser, and microbench floor loader.
module planner

import json2
import loader.runtime
import os

pub struct UnquantizedMatrix {
pub:
	name  string
	dtype string
	bytes u64
}

pub struct ModelWeightProfile {
pub mut:
	model_dir             string
	n_layers              int
	n_gdp_layers          int
	n_dsa_layers          int
	n_moe_layers          int
	n_dense_layers        int
	hidden_size           int
	dense_inter           int
	vocab_size            int
	n_experts             int
	top_k                 int
	moe_latent_dim        int
	moe_inter             int
	mtp_depth             int
	total_header_bytes    u64
	hot_exl3_bytes        u64
	hot_mxfp4_bytes       u64
	hot_nvfp4_bytes       u64
	hot_fp8_bytes         u64
	hot_int8_bytes        u64
	hot_bf16_bytes        u64
	hot_fp16_bytes        u64
	hot_fp32_bytes        u64
	hot_routed_bytes      u64
	hot_shared_bytes      u64
	lmhead_bytes          u64
	vision_bytes          u64
	mtp_bytes             u64
	mtp_bf16_bytes        u64
	mtp_active_bytes      u64
	embed_bytes           u64
	active_c1_bytes       u64
	active_exl3_bytes     u64
	active_bf16_bytes     u64
	active_mxfp4_routed_b u64
	unquantized_hot_mats  []UnquantizedMatrix
}

pub struct CuobjdumpKernelUsage {
pub:
	name          string
	regs          int
	stack_bytes   int
	shared_bytes  int
	local_bytes   int
	occupancy_pct f64
	is_spill      bool
}

pub struct CuobjdumpReport {
pub mut:
	kernels         []CuobjdumpKernelUsage
	spill_count     int
	min_occ_pct     f64
	avg_occ_pct     f64
	has_zero_spills bool
}

struct TensorGroup {
mut:
	best_rank  int
	best_fmt   string
	best_bytes u64
	raw_dtype  string
	is_2d      bool
}

fn tensor_base_and_role(name string) (string, string) {
	for sfx in ['.weight_global_scale', '.int8_w32_scales', '.weight_scale_inv', '.weight_scale',
		'.weight_packed', '.int8_w32', '.q_weight', '.trellis', '.scales', '.suh', '.svh', '.mul1',
		'.mcg', '.weight', '.bias'] {
		if name.ends_with(sfx) {
			return name[..name.len - sfx.len], sfx
		}
	}
	return name, ''
}

fn fmt_precedence_rank(fmt string) int {
	return match fmt {
		'exl3' { 7 }
		'mxfp4' { 6 }
		'nvfp4' { 5 }
		'int8_w32' { 4 }
		'fp8' { 3 }
		'bf16' { 2 }
		'fp16' { 1 }
		else { 0 }
	}
}

fn classify_bucket(name string) string {
	if name.contains('vision_encoder.') || name.contains('vision_tower.')
		|| name.contains('mm_projector') || name.starts_with('visual.')
		|| name.starts_with('patch_merger') || name.starts_with('vision_language_adapter') {
		return 'vision'
	}
	if name.starts_with('mtp_layers.') || name.starts_with('mtp_linear')
		|| name.starts_with('mtp_norm') || name.starts_with('mtp.') {
		return 'mtp'
	}
	if name.starts_with('tok_embeddings') || name.contains('embed_tokens')
		|| name.contains('ngram_embedding') {
		return 'embed'
	}
	if name == 'output' || name.starts_with('output.') || name == 'lm_head'
		|| name.starts_with('lm_head.') {
		return 'lmhead'
	}
	if name.contains('.experts.') {
		return 'routed'
	}
	return 'shared'
}

pub fn analyze_model_weights(model_dir string) !ModelWeightProfile {
	manifest := runtime.load_model_manifest(model_dir)!
	cfg := manifest.cfg
	mut n_gdp, mut n_dsa, mut n_moe, mut n_dense := 0, 0, 0, 0
	if cfg.layer_specs.len > 0 {
		for sp in cfg.layer_specs {
			if sp.has_gdp { n_gdp++ }
			if sp.has_dsa { n_dsa++ }
			if sp.has_moe { n_moe++ }
			if sp.has_dense_ffn { n_dense++ }
		}
	} else {
		n_dsa = cfg.num_hidden_layers
		if cfg.num_experts > 0 { n_moe = cfg.num_hidden_layers } else { n_dense = cfg.num_hidden_layers }
	}
	// Zero-payload scan strictly over safetensors JSON header index.
	// Precedence matches load_linear_first: EXL3 > MXFP4 > NVFP4 > INT8 > FP8 > BF16 > FP16 > FP32.
	mut groups := map[string]TensorGroup{}
	for tname, loc in manifest.tensor_index {
		base, role := tensor_base_and_role(tname)
		fmt := match role {
			'.trellis', '.q_weight', '.suh', '.svh', '.scales', '.mul1', '.mcg' { 'exl3' }
			'.weight_packed', '.weight_global_scale' { 'nvfp4' }
			'.int8_w32', '.int8_w32_scales' { 'int8_w32' }
			'.weight_scale_inv' { 'fp8' }
			'.weight_scale' { if loc.meta.dtype == 'U8' { 'mxfp4' } else { 'nvfp4' } }
			else {
				match loc.meta.dtype {
					'U8' { if '${base}.weight_scale' in manifest.tensor_index { 'mxfp4' } else { 'fp8' } }
					'F8_E4M3' { 'fp8' }
					'BF16' { 'bf16' }
					'F16' { 'fp16' }
					else { 'fp32' }
				}
			}
		}
		rank := fmt_precedence_rank(fmt)
		mut g := groups[base] or { TensorGroup{ best_rank: -1 } }
		if rank > g.best_rank {
			g.best_rank = rank
			g.best_fmt = fmt
			g.best_bytes = loc.meta.length
			g.raw_dtype = loc.meta.dtype
			g.is_2d = loc.meta.shape.len >= 2
		} else if rank == g.best_rank {
			g.best_bytes += loc.meta.length
			if loc.meta.shape.len >= 2 { g.is_2d = true }
		}
		groups[base] = g
	}
	mut wp := ModelWeightProfile{
		model_dir:      model_dir
		n_layers:       if cfg.num_hidden_layers > 0 { cfg.num_hidden_layers } else { n_gdp + n_dsa + n_moe + n_dense }
		n_gdp_layers:   n_gdp
		n_dsa_layers:   n_dsa
		n_moe_layers:   n_moe
		n_dense_layers: n_dense
		hidden_size:    cfg.hidden_size
		dense_inter:    cfg.intermediate_size
		vocab_size:     cfg.vocab_size
		n_experts:      cfg.num_experts
		top_k:          cfg.num_experts_per_tok
		moe_latent_dim: if cfg.moe_expert_latent_dim > 0 { cfg.moe_expert_latent_dim } else { cfg.hidden_size }
		moe_inter:      cfg.moe_intermediate_size
		mtp_depth:      if cfg.mtp_depth > 0 { cfg.mtp_depth } else { cfg.mtp_num_hidden_layers }
	}
	mut mtp_routed_bytes := u64(0)
	for base, g in groups {
		wp.total_header_bytes += g.best_bytes
		bucket := classify_bucket(base)
		match bucket {
			'vision' { wp.vision_bytes += g.best_bytes }
			'embed' { wp.embed_bytes += g.best_bytes }
			'mtp' {
				wp.mtp_bytes += g.best_bytes
				if base.contains('.experts.') {
					mtp_routed_bytes += g.best_bytes
				} else if g.best_fmt == 'bf16' || g.best_fmt == 'fp32' {
					wp.mtp_bf16_bytes += g.best_bytes
				}
			}
			else {
				if bucket == 'lmhead' { wp.lmhead_bytes += g.best_bytes }
				if bucket == 'routed' { wp.hot_routed_bytes += g.best_bytes }
				if bucket == 'shared' { wp.hot_shared_bytes += g.best_bytes }
				match g.best_fmt {
					'exl3' { wp.hot_exl3_bytes += g.best_bytes }
					'mxfp4' { wp.hot_mxfp4_bytes += g.best_bytes }
					'nvfp4' { wp.hot_nvfp4_bytes += g.best_bytes }
					'fp8' { wp.hot_fp8_bytes += g.best_bytes }
					'int8_w32' { wp.hot_int8_bytes += g.best_bytes }
					'bf16' { wp.hot_bf16_bytes += g.best_bytes }
					'fp16' { wp.hot_fp16_bytes += g.best_bytes }
					else { wp.hot_fp32_bytes += g.best_bytes }
				}
				if g.is_2d && g.best_fmt in ['bf16', 'fp32'] && g.best_bytes >= 65536 {
					wp.unquantized_hot_mats << UnquantizedMatrix{ base, g.raw_dtype, g.best_bytes }
				}
			}
		}
	}
	wp.unquantized_hot_mats.sort(a.bytes > b.bytes)
	wp.active_exl3_bytes = wp.hot_exl3_bytes
	wp.active_bf16_bytes = wp.hot_bf16_bytes + wp.hot_fp16_bytes + wp.hot_fp32_bytes + wp.hot_fp8_bytes + wp.hot_int8_bytes
	wp.active_mxfp4_routed_b = if wp.n_experts > 0 && wp.top_k > 0 {
		u64(f64(wp.hot_routed_bytes) * (f64(wp.top_k) / f64(wp.n_experts)))
	} else {
		wp.hot_routed_bytes
	}
	mtp_shared_b := if wp.mtp_bytes > mtp_routed_bytes { wp.mtp_bytes - mtp_routed_bytes } else { u64(0) }
	mtp_routed_act := if wp.n_experts > 0 && wp.top_k > 0 {
		u64(f64(mtp_routed_bytes) * (f64(wp.top_k) / f64(wp.n_experts)))
	} else {
		mtp_routed_bytes
	}
	wp.mtp_active_bytes = mtp_shared_b + mtp_routed_act
	wp.active_c1_bytes = wp.active_exl3_bytes + wp.active_bf16_bytes + wp.active_mxfp4_routed_b
	return wp
}

pub fn parse_cuobjdump_resource_usage(text string, hw HardwareSpec) CuobjdumpReport {
	mut kernels := []CuobjdumpKernelUsage{}
	mut cur_name := ''
	mut spills, mut occ_sum, mut min_occ := 0, 0.0, 100.0
	max_thr := if hw.max_threads_per_sm > 0 { hw.max_threads_per_sm } else { 1536 }
	regs_sm := if hw.regs_per_sm > 0 { hw.regs_per_sm } else { 65536 }
	smem_sm := if hw.smem_per_sm_bytes > 0 { hw.smem_per_sm_bytes } else { 102400 }
	warp_sz := if hw.warp_size > 0 { hw.warp_size } else { 32 }
	block_thr := 256
	for raw_line in text.split_into_lines() {
		line := raw_line.trim_space()
		if line.starts_with('Function ') && line.ends_with(':') {
			cur_name = line[9..line.len - 1].trim_space()
			continue
		}
		if cur_name.len == 0 || !line.contains('REG:') { continue }
		mut regs, mut stack_b, mut shared_b, mut local_b := 0, 0, 0, 0
		for tok in line.fields() {
			if tok.starts_with('REG:') { regs = tok[4..].int() }
			else if tok.starts_with('STACK:') { stack_b = tok[6..].int() }
			else if tok.starts_with('SHARED:') { shared_b = tok[7..].int() }
			else if tok.starts_with('SMEM:') { shared_b = tok[5..].int() }
			else if tok.starts_with('LOCAL:') { local_b = tok[6..].int() }
		}
		blks_thr := max_thr / block_thr
		blks_reg := if regs > 0 {
			regs_per_warp := ((regs * warp_sz + 255) / 256) * 256
			(regs_sm / regs_per_warp) / (block_thr / warp_sz)
		} else { blks_thr }
		blks_smem := if shared_b > 0 { smem_sm / shared_b } else { blks_thr }
		mut active_blks := blks_thr
		if blks_reg < active_blks { active_blks = blks_reg }
		if blks_smem < active_blks { active_blks = blks_smem }
		if active_blks < 0 { active_blks = 0 }
		occ := (f64(active_blks * block_thr) / f64(max_thr)) * 100.0
		is_spill := stack_b > 0 || local_b > 0
		if is_spill { spills++ }
		if occ < min_occ { min_occ = occ }
		occ_sum += occ
		kernels << CuobjdumpKernelUsage{ cur_name, regs, stack_b, shared_b, local_b, occ, is_spill }
		cur_name = ''
	}
	return CuobjdumpReport{
		kernels:         kernels
		spill_count:     spills
		min_occ_pct:     if kernels.len > 0 { min_occ } else { 0.0 }
		avg_occ_pct:     if kernels.len > 0 { occ_sum / f64(kernels.len) } else { 0.0 }
		has_zero_spills: spills == 0
	}
}

pub fn load_microbench_floors(path string, arch string) map[string]f64 {
	mut floors := map[string]f64{}
	if path.len == 0 || !os.is_file(path) { return floors }
	txt := os.read_file(path) or { return floors }
	root := (json2.decode[json2.Any](txt) or { return floors }).as_map()
	arches := (root['arches'] or { return floors }).as_map()
	entries := (arches[arch] or { return floors }).as_array()
	for entry in entries {
		m := entry.as_map()
		name := (m['metric'] or { continue }).str()
		floors[name] = (m['floor'] or { continue }).f64()
	}
	return floors
}
