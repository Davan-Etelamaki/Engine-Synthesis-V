module diffusion

import cuda
import math
import os
import tokenizer

const gpu_buf_arena_align = u64(256)
const gpu_buf_arena_min_block = u64(1 << 20) // 1 MiB minimum backing block
const gpu_buf_arena_max_chunk = u64(64) << 20 // 64 MiB max reusable chunk size

fn gpu_arena_align_up(n u64, align u64) !u64 {
	if n > (u64(0xffffffffffffffff) - (align - 1)) {
		return error('GpuBufScope: byte count overflow (${n})')
	}
	return (n + align - 1) & ~(align - 1)
}

fn gpu_buf_scope_next_chunk_cap(cur_total_cap u64, aligned u64) !u64 {
	half_max := gpu_buf_arena_max_chunk / 2
	base := if cur_total_cap == 0 {
		if aligned > gpu_buf_arena_min_block { aligned } else { gpu_buf_arena_min_block }
	} else if cur_total_cap < gpu_buf_arena_max_chunk {
		if aligned > cur_total_cap { aligned } else { cur_total_cap }
	} else if aligned > half_max {
		// Exact-fit chunks in (32 MiB, 64 MiB] and > 64 MiB avoid unuseable tail waste
		// when a second allocation of the same size cannot fit in a 64 MiB chunk.
		aligned
	} else {
		gpu_buf_arena_max_chunk
	}
	return gpu_arena_align_up(base, gpu_buf_arena_align)!
}

struct GpuArenaBlock {
mut:
	ptr      voidptr
	capacity u64
	offset   u64
}

struct GpuArenaMark {
	block_idx int
	block     voidptr
	offset    u64
}

// GpuBufScope is a persistent multi-chunk reusable 256-byte-aligned device bump arena.
// reset() rewinds all chunk offsets to 0 without freeing VRAM so denoising steps reuse
// every chunk in exact order with zero driver overhead and zero O(N^2) retired graveyard.
// active tracks blocks[0].ptr and capacity tracks total bytes across all blocks so
// CUDA Graph capture keys stay stable once warmup completes.
struct GpuBufScope {
mut:
	blocks       []GpuArenaBlock
	cur_idx      int
	active       voidptr
	capacity     u64
	offset       u64
	retired      []voidptr
	retired_caps []u64
	alloc_count  int
	grow_count   int
}

fn (mut s GpuBufScope) reserve(exact_bytes u64, stream cuda.Stream) ! {
	if exact_bytes == 0 {
		return
	}
	aligned := gpu_arena_align_up(exact_bytes, gpu_buf_arena_align)!
	if s.blocks.len == 1 && s.blocks[0].offset == 0 && s.blocks[0].capacity >= aligned {
		s.cur_idx = 0
		s.active = s.blocks[0].ptr
		s.offset = 0
		return
	}
	for b in s.blocks {
		if b.offset != 0 {
			return error('GpuBufScope.reserve: active block is non-empty (offset=${b.offset})')
		}
	}
	if (s.blocks.len > 0 || s.retired.len > 0) && stream != unsafe { nil } {
		sync_stream_log(stream, 'GpuBufScope.reserve')
	}
	s.free_all()
	new_block := cuda.malloc_device(aligned)!
	s.blocks << GpuArenaBlock{
		ptr:      new_block
		capacity: aligned
		offset:   0
	}
	s.cur_idx = 0
	s.active = new_block
	s.capacity = aligned
	s.offset = 0
	s.grow_count++
}

fn (mut s GpuBufScope) alloc(bytes u64) !voidptr {
	if bytes == 0 {
		return error('GpuBufScope.alloc: byte count must be > 0')
	}
	aligned := gpu_arena_align_up(bytes, gpu_buf_arena_align)!
	if s.blocks.len > 0 && s.cur_idx >= 0 && s.cur_idx < s.blocks.len {
		blk := s.blocks[s.cur_idx]
		if blk.offset <= blk.capacity && aligned <= blk.capacity - blk.offset {
			ptr := unsafe { voidptr(u64(blk.ptr) + blk.offset) }
			s.blocks[s.cur_idx].offset += aligned
			s.offset = s.blocks[s.cur_idx].offset
			s.alloc_count++
			return ptr
		}
		for i := s.cur_idx + 1; i < s.blocks.len; i++ {
			b := s.blocks[i]
			if b.offset <= b.capacity && aligned <= b.capacity - b.offset {
				s.cur_idx = i
				ptr := unsafe { voidptr(u64(b.ptr) + b.offset) }
				s.blocks[i].offset += aligned
				s.offset = s.blocks[i].offset
				s.alloc_count++
				return ptr
			}
		}
	}
	chunk_cap := gpu_buf_scope_next_chunk_cap(s.capacity, aligned)!
	new_total := checked_add_u64(s.capacity, chunk_cap)!
	new_block := cuda.malloc_device(chunk_cap)!
	s.blocks << GpuArenaBlock{
		ptr:      new_block
		capacity: chunk_cap
		offset:   aligned
	}
	s.cur_idx = s.blocks.len - 1
	s.active = s.blocks[0].ptr
	s.capacity = new_total
	s.offset = aligned
	s.grow_count++
	s.alloc_count++
	return new_block
}

fn (s &GpuBufScope) save_mark() GpuArenaMark {
	if s.blocks.len == 0 || s.cur_idx < 0 || s.cur_idx >= s.blocks.len {
		return GpuArenaMark{
			block_idx: -1
		}
	}
	b := s.blocks[s.cur_idx]
	return GpuArenaMark{
		block_idx: s.cur_idx
		block:     b.ptr
		offset:    b.offset
	}
}

fn (mut s GpuBufScope) restore_mark(m GpuArenaMark) {
	if m.block_idx < 0 || m.block_idx >= s.blocks.len {
		if m.block_idx == -1 && m.block == unsafe { nil } && m.offset == 0 {
			s.reset()
		}
		return
	}
	if s.blocks[m.block_idx].ptr != m.block || m.offset > s.blocks[m.block_idx].offset {
		return
	}
	s.cur_idx = m.block_idx
	s.blocks[m.block_idx].offset = m.offset
	for j := m.block_idx + 1; j < s.blocks.len; j++ {
		s.blocks[j].offset = 0
	}
	s.offset = m.offset
}

// reset rewinds every chunk offset to 0 without freeing backing VRAM blocks
// so repeated forward passes reuse all chunks in exact order with zero driver overhead.
pub fn (mut s GpuBufScope) reset() {
	for i := 0; i < s.blocks.len; i++ {
		s.blocks[i].offset = 0
	}
	s.cur_idx = 0
	s.offset = 0
}

// reset_and_trim rewinds all chunk offsets to 0 and releases any retired blocks
// after synchronizing stream.
pub fn (mut s GpuBufScope) reset_and_trim(stream cuda.Stream) {
	if s.retired.len > 0 {
		if stream != unsafe { nil } {
			sync_stream_log(stream, 'GpuBufScope.reset_and_trim')
		}
		for i := s.retired.len - 1; i >= 0; i-- {
			if s.retired[i] != unsafe { nil } {
				cuda.free_device(s.retired[i])
			}
		}
		s.retired.clear()
		s.retired_caps.clear()
	}
	s.reset()
}

fn (mut s GpuBufScope) free_all() {
	for i := s.retired.len - 1; i >= 0; i-- {
		if s.retired[i] != unsafe { nil } {
			cuda.free_device(s.retired[i])
		}
	}
	s.retired.clear()
	s.retired_caps.clear()
	for i := s.blocks.len - 1; i >= 0; i-- {
		if s.blocks[i].ptr != unsafe { nil } {
			cuda.free_device(s.blocks[i].ptr)
		}
	}
	s.blocks.clear()
	s.cur_idx = 0
	s.active = unsafe { nil }
	s.capacity = 0
	s.offset = 0
}

fn (s &GpuBufScope) total_vram_bytes() u64 {
	mut total := s.capacity
	for c in s.retired_caps {
		total += c
	}
	return total
}

const flux3_klein_default_tap_layers = [4, 8, 12, 16, 20, 24, 28, 32]

// ddim_ve_vp_scales computes (ab_t, ab_n, sqrt_ab_t, inv_sqrt_ab_n) to convert
// VE-scaled latents (x_0 + sigma*eps) into VP-scaled DDIM inputs and back.
fn ddim_ve_vp_scales(sigma_t f64, sigma_next f64) !(f32, f32, f32, f32) {
	if !is_finite_f32(f32(sigma_t)) || !is_finite_f32(f32(sigma_next)) || sigma_t < 0.0
		|| sigma_next < 0.0 {
		return error('ddim_ve_vp_scales: invalid sigmas t=${sigma_t} next=${sigma_next}')
	}
	if sigma_next > sigma_t {
		return error('ddim_ve_vp_scales: non-monotonic sigmas t=${sigma_t} next=${sigma_next}')
	}
	ab_t_64 := 1.0 / (1.0 + sigma_t * sigma_t)
	ab_n_64 := 1.0 / (1.0 + sigma_next * sigma_next)
	ab_t := f32(ab_t_64)
	ab_n := f32(ab_n_64)
	if ab_t <= 0.0 || ab_n <= 0.0 || ab_n < ab_t {
		return error('ddim_ve_vp_scales: alpha_bar out of range ab_t=${ab_t} ab_n=${ab_n}')
	}
	sqrt_ab_t := f32(math.sqrt(ab_t_64))
	inv_sqrt_ab_n := f32(1.0 / math.sqrt(ab_n_64))
	return ab_t, ab_n, sqrt_ab_t, inv_sqrt_ab_n
}

fn dir_has_te_component_files(dir string) bool {
	if !os.is_dir(dir) {
		return false
	}
	if os.is_file(os.join_path(dir, 'config.json'))
		|| os.is_file(os.join_path(dir, 'quantization.json'))
		|| dir_has_safetensors_file(dir) {
		return true
	}
	for sub in ['5bit', '4bit', '3bit'] {
		cand := os.join_path(dir, sub)
		if os.is_dir(cand) && (os.is_file(os.join_path(cand, 'quantization.json'))
			|| dir_has_safetensors_file(cand)) {
			return true
		}
	}
	return false
}

fn resolve_secondary_text_encoder_dir(model_dir string) string {
	return os.join_path(model_dir, 'text_encoder_2')
}

fn try_load_multi_t5_unigram(model_dir string) (tokenizer.UnigramTokenizer, bool) {
	candidates := [
		os.join_path(model_dir, 'tokenizer_2', 'tokenizer.json'),
		os.join_path(model_dir, 'text_encoder_2', 'tokenizer.json'),
	]
	for p in candidates {
		if os.is_file(p) {
			tok := tokenizer.load_unigram_tokenizer(p) or {
				eprintln('[diffusion] load_unigram_tokenizer failed for ${p}: ${err}')
				continue
			}
			return tok, true
		}
	}
	return tokenizer.UnigramTokenizer{}, false
}

fn multi_tokenize_t5_ids(tok &tokenizer.UnigramTokenizer, prompt string, cfg &T5EncoderConfig, emb_patch &PromptEmbeddingPatch) ![]int {
	if tok == unsafe { nil } {
		return error('multi_tokenize_t5_ids: T5 Unigram tokenizer is nil')
	}
	tok_ref := unsafe { tok }
	raw_ids, _, _ := te_split_prompt_for_patch(prompt, emb_patch, fn [tok_ref] (seg string) []u32 {
		return tok_ref.encode(seg)
	}, u32(0), cfg.eos_token_id, false, true)
	max_len := cfg.max_length
	if max_len <= 0 {
		return error('multi_tokenize_t5_ids: invalid max_length=${max_len}')
	}
	mut ids := []int{len: max_len, init: 0}
	copy_len := if raw_ids.len < max_len { raw_ids.len } else { max_len }
	for i := 0; i < copy_len; i++ {
		ids[i] = int(raw_ids[i])
	}
	if raw_ids.len > max_len {
		ids[max_len - 1] = int(cfg.eos_token_id)
	}
	return ids
}

fn is_multi_arch_supported(arch DiffusionArch) bool {
	return match arch {
		.flux3_klein, .flux1, .flux2, .sd35, .sdxl, .sd15 { true }
		.qwen_image_21, .qwen_image_v1 { false }
	}
}

fn dir_has_safetensors_file(dir string) bool {
	if !os.is_dir(dir) {
		return false
	}
	entries := os.ls(dir) or {
		eprintln('[diffusion] os.ls failed for ${dir}: ${err}')
		return false
	}
	for e in entries {
		if e.to_lower().ends_with('.safetensors') && os.is_file(os.join_path(dir, e)) {
			return true
		}
	}
	return false
}

fn dir_has_quant_manifest(dir string) bool {
	return os.is_dir(dir) && os.is_file(os.join_path(dir, 'quantization.json'))
}

// resolve_multi_backbone_dir resolves a checkpoint path to its concrete
// single-file .safetensors path or backbone directory. Enforces default-DENY.
// release_diffusion_stream releases all per-stream diffusion workspaces/handles
// and destroys the CUDA stream, then verifies with the process-local diagnostics
// that zero workspace bytes and zero cublasLt handles remain bound to this stream.
// A non-zero residual is a teardown leak and fails loudly instead of leaking VRAM.
// diffusion_stream_teardown_is_clean is the fail-closed predicate used by
// release_diffusion_stream: any residual workspace bytes or cublasLt handles
// bound to a destroyed stream is a leak.
fn diffusion_stream_teardown_is_clean(workspace_bytes u64, cublaslt_handles u32) bool {
	return workspace_bytes == 0 && cublaslt_handles == 0
}

pub fn release_diffusion_stream(stream cuda.Stream) {
	if stream == unsafe { nil } {
		return
	}
	cuda.stream_destroy(stream)
	ws := cuda.es_diff_live_workspace_bytes(stream)
	handles := cuda.es_diff_live_lt_handle_count(stream)
	if !diffusion_stream_teardown_is_clean(ws, handles) {
		panic('diffusion stream teardown leak: workspace_bytes=${ws} cublaslt_handles=${handles}')
	}
}

pub fn resolve_multi_backbone_dir(model_path string) !string {
	clean := model_path.trim_space()
	if clean.len == 0 {
		return error('resolve_multi_backbone_dir: model_path must not be empty')
	}
	if os.is_file(clean) {
		if clean.to_lower().ends_with('.safetensors') {
			return clean
		}
		return error('resolve_multi_backbone_dir: file is not a .safetensors checkpoint: ${clean}')
	}
	if !os.is_dir(clean) {
		return error('resolve_multi_backbone_dir: path does not exist: ${clean}')
	}
	if dir_has_quant_manifest(clean) {
		return clean
	}
	for quant_sub in ['5bit', '4bit', '3bit'] {
		cand := os.join_path(clean, quant_sub)
		if dir_has_quant_manifest(cand) {
			return cand
		}
	}
	for sub in ['transformer', 'unet'] {
		cand := os.join_path(clean, sub)
		if dir_has_quant_manifest(cand) || dir_has_safetensors_file(cand) {
			return cand
		}
	}
	return error('resolve_multi_backbone_dir: no valid backbone found in ${clean}')
}

fn load_gpu_dense_dir_weights(dir string, arch DiffusionArch, stream cuda.Stream) !GpuModelWeights {
	entries := os.ls(dir)!
	mut files := []string{}
	for e in entries {
		full := os.join_path(dir, e)
		if e.to_lower().ends_with('.safetensors') && os.is_file(full) {
			files << full
		}
	}
	files.sort()
	if files.len == 0 {
		return error('no .safetensors files found in ${dir}')
	}
	mut w := GpuModelWeights{
		arch: arch
	}
	mut stage := []u8{len: int(gpu_weights_chunk_bytes)}
	mut max_bf16 := u64(0)
	for path in files {
		hdr := read_safetensors_header(path) or {
			free_gpu_weights(mut w)
			return err
		}
		mut keys := hdr.tensors.keys()
		keys.sort()
		max_bf16 = upload_dense_file_to_gpu(path, &hdr, keys, mut w, mut stage, max_bf16,
			stream) or {
			free_gpu_weights(mut w)
			return err
		}
	}
	if max_bf16 > 0 {
		ensure_gpu_workspace(mut w, compute_bounded_cast_bytes(max_bf16)) or {
			free_gpu_weights(mut w)
			return err
		}
	}
	return w
}

fn load_gpu_component_weights(path string, arch DiffusionArch, stream cuda.Stream, allow_dense_fallback bool) !GpuModelWeights {
	if os.is_file(path) {
		return load_gpu_singlefile_weights(path, stream)
	}
	if !os.is_dir(path) {
		return error('component path does not exist: ${path}')
	}
	if dir_has_quant_manifest(path) {
		return load_gpu_exl3_manifest_weights(path, arch, stream)
	}
	for quant_sub in ['5bit', '4bit', '3bit'] {
		cand := os.join_path(path, quant_sub)
		if dir_has_quant_manifest(cand) {
			return load_gpu_exl3_manifest_weights(cand, arch, stream)
		}
	}
	return load_gpu_sharded_exl3_weights(path, arch, stream) or {
		if allow_dense_fallback && err.msg().contains('no EXL3 trellis layers found') {
			return load_gpu_dense_dir_weights(path, arch, stream)
		}
		return err
	}
}

fn find_optional_subdir(root string, resolved string, name string) string {
	for base in [root, resolved] {
		if base != root && base == resolved && !os.is_dir(base) {
			continue
		}
		cand := os.join_path(base, name)
		if os.is_dir(cand) && (dir_has_quant_manifest(cand) || dir_has_safetensors_file(cand)) {
			return cand
		}
	}
	return ''
}

fn multi_h2d_sync(dst voidptr, src voidptr, bytes u64, stream cuda.Stream, label string) ! {
	d2_check_rc(cuda.memcpy_async(dst, src, bytes, cuda.cuda_memcpy_host_to_device, stream),
		'${label}: H2D copy (${bytes}B)')!
	d2_check_rc(cuda.stream_synchronize(stream), '${label}: stream sync after H2D')!
}

// resolve_nested_quant_dir returns model_dir when quantization.json resides at
// root, or the first nested precision subdirectory (5bit/4bit/3bit) containing it.
fn resolve_nested_quant_dir(model_dir string) string {
	if os.is_file(os.join_path(model_dir, 'quantization.json')) {
		return model_dir
	}
	for sub in ['5bit', '4bit', '3bit'] {
		cand := os.join_path(model_dir, sub)
		if os.is_file(os.join_path(cand, 'quantization.json')) {
			return cand
		}
	}
	return ''
}

fn is_distilled_diffusion_model(name_or_path string) bool {
	low := name_or_path.to_lower()
	for kw in ['lightning', 'turbo', 'hyper', 'lcm', 'dmd2', 'dmd'] {
		if low.contains(kw) {
			return true
		}
	}
	return false
}

fn build_full_ddpm_trailing_sigmas(steps int) ![]f64 {
	mut full := []f64{len: sd_unet_ddpm_sigma_table.len + 1}
	for i := 0; i < sd_unet_ddpm_sigma_table.len; i++ {
		full[i] = sd_unet_ddpm_sigma_table[sd_unet_ddpm_sigma_table.len - 1 - i]
	}
	full[sd_unet_ddpm_sigma_table.len] = 0.0
	return build_trailing_sigmas(steps, full)
}

fn multi_stage_needs_cfg(flux_has_guidance_emb bool, plan &WorkflowPlan, stage &WorkflowStage) bool {
	g := if is_finite_f32(stage.cfg_scale) { stage.cfg_scale } else { f32(1.0) }
	nag_active := plan.guidance_mode == .nag && is_finite_f32(plan.nag_scale)
		&& plan.nag_scale > f32(1.0)
	if nag_active {
		return true
	}
	if !flux_has_guidance_emb {
		return math.abs(f64(g) - 1.0) > 1e-6
	}
	want_dual_flux := plan.guidance_mode != .cfg || plan.negative_prompt.trim_space().len > 0
		|| (is_finite_f32(plan.rescale_phi) && plan.rescale_phi > f32(0.0))
		|| plan.guidance_clamp.enabled
	if !want_dual_flux {
		return false
	}
	return math.abs(f64(g) - 1.0) > 1e-6 || plan.negative_prompt.trim_space().len > 0
}

fn multi_resolve_schedule_sigmas_ext(arch DiffusionArch, stage &WorkflowStage, steps int, seq_len int, is_distilled bool) !([]f64, []f64) {
	mut sched := stage.scheduler
	if arch == .flux3_klein {
		if sched in [.karras, .ddim, .beta, .sgm_uniform, .normal] {
			return error('generate_gpu: scheduler=${sched.str()} is incompatible with flux3_klein')
		}
		pairs := flux3_klein_flow_map_sigmas(steps, 6.93)!
		mut sigmas := []f64{len: steps + 1}
		mut dts := []f64{len: steps}
		for i in 0 .. steps {
			sigmas[i] = pairs[i].t
			dts[i] = pairs[i].target_t - pairs[i].t
		}
		sigmas[steps] = 0.0
		return sigmas, dts
	}
	if arch == .sdxl || arch == .sd15 {
		if sched == .flow_map_klein {
			return error('generate_gpu: scheduler=flow_map_klein is incompatible with ${arch.str()}')
		}
		if sched in [.flow_match, .flow_match_turbo] {
			sched = if arch == .sdxl { SchedulerKind.karras } else { SchedulerKind.ddim }
		}
	} else {
		if sched == .flow_map_klein {
			return error('generate_gpu: scheduler=flow_map_klein is incompatible with ${arch.str()}')
		}
		if sched in [.karras, .ddim, .beta, .sgm_uniform, .normal] {
			return error('generate_gpu: scheduler=${sched.str()} is incompatible with flow-matching arch ${arch.str()}')
		}
	}
	sigmas := if is_distilled && (arch == .sdxl || arch == .sd15) {
		build_full_ddpm_trailing_sigmas(steps)!
	} else if is_distilled {
		base_sigmas := build_sigmas(sched, steps, seq_len)!
		build_trailing_sigmas(steps, base_sigmas)!
	} else {
		build_sigmas(sched, steps, seq_len)!
	}
	mut dts := []f64{len: steps}
	for i in 0 .. steps {
		dts[i] = sigmas[i + 1] - sigmas[i]
	}
	return sigmas, dts
}

fn try_load_multi_clip_bpe(te_dir string, model_dir string) (tokenizer.BpeTokenizer, bool) {
	candidates := [
		os.join_path(te_dir, 'tokenizer.json'),
		os.join_path(te_dir, 'tokenizer', 'tokenizer.json'),
		os.join_path(model_dir, 'tokenizer.json'),
		os.join_path(model_dir, 'tokenizer', 'tokenizer.json'),
	]
	for p in candidates {
		if p.len > 0 && os.is_file(p) {
			tok := tokenizer.load_bpe_tokenizer(p) or {
				eprintln('[diffusion] load_bpe_tokenizer failed for ${p}: ${err}')
				continue
			}
			return tok, true
		}
	}
	return tokenizer.BpeTokenizer{}, false
}

fn multi_tokenize_clip_ids(tok &tokenizer.BpeTokenizer, prompt string, cfg &ClipEncoderConfig, emb_patch &PromptEmbeddingPatch) ![]int {
	if tok == unsafe { nil } {
		return error('multi_tokenize_clip_ids: CLIP BPE tokenizer is nil')
	}
	tok_ref := unsafe { tok }
	raw_ids, _, _ := te_split_prompt_for_patch(prompt, emb_patch, fn [tok_ref] (seg string) []u32 {
		return tok_ref.encode(seg)
	}, cfg.bos_token_id, cfg.eos_token_id, true, true)
	max_len := cfg.max_position_embeddings
	if max_len <= 0 {
		return error('multi_tokenize_clip_ids: invalid max_position_embeddings=${max_len}')
	}
	mut ids := []int{len: max_len, init: int(cfg.pad_token_id)}
	copy_len := if raw_ids.len < max_len { raw_ids.len } else { max_len }
	for i := 0; i < copy_len; i++ {
		ids[i] = int(raw_ids[i])
	}
	if raw_ids.len > max_len {
		ids[max_len - 1] = int(cfg.eos_token_id)
	}
	return ids
}

fn multi_init_latent_for_arch(arch DiffusionArch, base_lat []f32, noise []f32, sigma_start f64, is_img2img bool) ![]f32 {
	if !is_img2img {
		if arch == .sd15 || arch == .sdxl {
			mut out := []f32{len: noise.len}
			s0 := f32(sigma_start)
			for i := 0; i < noise.len; i++ {
				out[i] = s0 * noise[i]
			}
			return out
		}
		return noise.clone()
	}
	if base_lat.len != noise.len {
		return error('multi_init_latent_for_arch: length mismatch ${base_lat.len} != ${noise.len}')
	}
	mut out := []f32{len: base_lat.len}
	if arch == .sd15 || arch == .sdxl {
		s0 := f32(sigma_start)
		for i := 0; i < base_lat.len; i++ {
			out[i] = base_lat[i] + s0 * noise[i]
		}
	} else {
		s0 := f32(sigma_start)
		for i := 0; i < base_lat.len; i++ {
			out[i] = (1.0 - s0) * base_lat[i] + s0 * noise[i]
		}
	}
	return out
}

fn multi_mask_pixel_val(pixels []u8, off int, ch int) f32 {
	r := f32(pixels[off])
	g := if ch >= 3 { f32(pixels[off + 1]) } else { r }
	b := if ch >= 3 { f32(pixels[off + 2]) } else { r }
	lum := 0.299 * r + 0.587 * g + 0.114 * b
	if ch == 4 {
		a := f32(pixels[off + 3])
		if a < 255.0 {
			return (if lum <= 0.5 { a } else { lum * (a / 255.0) }) / 255.0
		}
	}
	return lum / 255.0
}

fn multi_downsample_mask_to_latent(mask_px &DecodedPixels, lat_h int, lat_w int) []f32 {
	mut m_lat := []f32{len: lat_h * lat_w}
	ch := mask_px.channels
	for y in 0 .. lat_h {
		y0 := (y * mask_px.height) / lat_h
		mut y1 := ((y + 1) * mask_px.height) / lat_h
		if y1 <= y0 {
			y1 = if y0 + 1 <= mask_px.height { y0 + 1 } else { mask_px.height }
		}
		for x in 0 .. lat_w {
			x0 := (x * mask_px.width) / lat_w
			mut x1 := ((x + 1) * mask_px.width) / lat_w
			if x1 <= x0 {
				x1 = if x0 + 1 <= mask_px.width { x0 + 1 } else { mask_px.width }
			}
			mut sum := f32(0.0)
			mut cnt := 0
			for my in y0 .. y1 {
				row := my * mask_px.width
				for mx in x0 .. x1 {
					sum += multi_mask_pixel_val(mask_px.pixels, (row + mx) * ch, ch)
					cnt++
				}
			}
			m_lat[y * lat_w + x] = if cnt > 0 { sum / f32(cnt) } else { f32(0.0) }
		}
	}
	return m_lat
}

fn multi_pad_hidden_cols_bf16(d_src voidptr, src_dim int, dst_dim int, seq_len int, stream cuda.Stream) !GpuTensorBuf {
	if dst_dim < src_dim {
		return error('multi_pad_hidden_cols_bf16: dst_dim ${dst_dim} < src_dim ${src_dim}')
	}
	total_bytes := checked_mul_u64(checked_mul_u64(u64(seq_len), u64(dst_dim))!, u64(2))!
	d_out := cuda.malloc_device(total_bytes)!
	rc_z := cuda.memset_async(d_out, 0, total_bytes, stream)
	if rc_z != 0 {
		cuda.free_device(d_out)
		return error('multi_pad_hidden_cols_bf16: zero-init failed rc=${rc_z}')
	}
	row_src := u64(src_dim) * 2
	row_dst := u64(dst_dim) * 2
	rc_c := cuda.memcpy_2d_async(d_out, row_dst, d_src, row_src, row_src, u64(seq_len),
		cuda.cuda_memcpy_device_to_device, stream)
	if rc_c != 0 {
		cuda.free_device(d_out)
		return error('multi_pad_hidden_cols_bf16: copy failed rc=${rc_c}')
	}
	return GpuTensorBuf{
		name:    'sd35_padded_clip_hidden'
		dev_ptr: d_out
		bytes:   total_bytes
		dtype:   'BF16'
		shape:   [i64(seq_len), i64(dst_dim)]
	}
}

fn multi_concat_hidden_rows_bf16(d_a voidptr, rows_a int, d_b voidptr, rows_b int, dim int, stream cuda.Stream) !GpuTensorBuf {
	total_rows := rows_a + rows_b
	bytes_a := checked_mul_u64(checked_mul_u64(u64(rows_a), u64(dim))!, u64(2))!
	bytes_b := checked_mul_u64(checked_mul_u64(u64(rows_b), u64(dim))!, u64(2))!
	total_bytes := checked_add_u64(bytes_a, bytes_b)!
	d_out := cuda.malloc_device(total_bytes)!
	rc_a := cuda.memcpy_async(d_out, d_a, bytes_a, cuda.cuda_memcpy_device_to_device, stream)
	rc_b := cuda.memcpy_async(unsafe { voidptr(u64(d_out) + bytes_a) }, d_b, bytes_b,
		cuda.cuda_memcpy_device_to_device, stream)
	if rc_a != 0 || rc_b != 0 {
		cuda.free_device(d_out)
		return error('multi_concat_hidden_rows_bf16: copy failed (${rc_a},${rc_b})')
	}
	return GpuTensorBuf{
		name:    'sd35_concat_txt_hidden'
		dev_ptr: d_out
		bytes:   total_bytes
		dtype:   'BF16'
		shape:   [i64(total_rows), i64(dim)]
	}
}

fn multi_concat_hidden_cols_bf16(d_a voidptr, dim_a int, d_b voidptr, dim_b int, seq_len int, stream cuda.Stream) !GpuTensorBuf {
	total_dim := dim_a + dim_b
	total_bytes := checked_mul_u64(checked_mul_u64(u64(seq_len), u64(total_dim))!, u64(2))!
	d_out := cuda.malloc_device(total_bytes)!
	row_a := u64(dim_a) * 2
	row_b := u64(dim_b) * 2
	row_tot := u64(total_dim) * 2
	rc_a := cuda.memcpy_2d_async(d_out, row_tot, d_a, row_a, row_a, u64(seq_len),
		cuda.cuda_memcpy_device_to_device, stream)
	if rc_a != 0 {
		cuda.free_device(d_out)
		return error('multi_concat_hidden_cols_bf16: copy A failed rc=${rc_a}')
	}
	dst_b := unsafe { voidptr(u64(d_out) + row_a) }
	rc_b := cuda.memcpy_2d_async(dst_b, row_tot, d_b, row_b, row_b, u64(seq_len),
		cuda.cuda_memcpy_device_to_device, stream)
	if rc_b != 0 {
		cuda.free_device(d_out)
		return error('multi_concat_hidden_cols_bf16: copy B failed rc=${rc_b}')
	}
	return GpuTensorBuf{
		name:    'sdxl_dual_clip_hidden'
		dev_ptr: d_out
		bytes:   total_bytes
		dtype:   'BF16'
		shape:   [i64(seq_len), i64(total_dim)]
	}
}

// box_gpu_weights transfers single ownership of w into a heap-allocated box
// and zeroes the source struct so a subsequent free_gpu_weights(mut w) cannot double-free.
fn box_gpu_weights(mut w GpuModelWeights) &GpuModelWeights {
	boxed := &GpuModelWeights{
		...w
	}
	w = GpuModelWeights{}
	return boxed
}

@[unsafe]
fn free_gpu_weights_slot(w &GpuModelWeights) &GpuModelWeights {
	if w != unsafe { nil } {
		mut mw := unsafe { w }
		free_gpu_weights(mut mw)
	}
	return unsafe { nil }
}

fn multi_has_weights(w &GpuModelWeights) bool {
	if w == unsafe { nil } {
		return false
	}
	return w.dense_tensors.len > 0 || w.exl3_layers.len > 0
}

fn multi_nchw_f32_to_rgb_u8(nchw []f32, width int, height int) ![]u8 {
	plane := width * height
	if nchw.len < 3 * plane {
		return error('multi_nchw_f32_to_rgb_u8: buffer too small (${nchw.len} < ${3 * plane})')
	}
	mut rgb := []u8{len: plane * 3}
	for y in 0 .. height {
		for x in 0 .. width {
			p := y * width + x
			dst := p * 3
			for ch in 0 .. 3 {
				v := nchw[ch * plane + p]
				if !is_finite_f32(v) {
					return error('multi_nchw_f32_to_rgb_u8: non-finite pixel at (${x},${y}) ch=${ch}')
				}
				scaled := int(math.round(f64((v + 1.0) * 0.5 * 255.0)))
				rgb[dst + ch] = if scaled < 0 {
					u8(0)
				} else if scaled > 255 {
					u8(255)
				} else {
					u8(scaled)
				}
			}
		}
	}
	return rgb
}

// multi_normalize_control_maps_rgb normalizes decoded control maps (c=1..4) to
// 3-channel RGB at exact (target_w, target_h) using default just_resize mode.
fn multi_normalize_control_maps_rgb(maps []DecodedPixels, target_w int, target_h int) ![][]f32 {
	if target_w <= 0 || target_h <= 0 {
		return error('generate_gpu: invalid control map target dims ${target_w}x${target_h}')
	}
	if maps.len == 0 {
		return error('generate_gpu: control maps must not be empty')
	}
	mut out := [][]f32{cap: maps.len}
	for ci, px in maps {
		norm := normalize_init_image_rgb(&px, target_w, target_h) or {
			return error('generate_gpu: control_maps[${ci}] normalize failed: ${err}')
		}
		out << rgb_hwc_u8_to_nchw_f32(norm.pixels, target_w, target_h)!
	}
	return out
}

// multi_normalize_control_maps_rgb_ext normalizes decoded control maps (c=1..4) to
// 3-channel RGB at exact (target_w, target_h), honoring each stage ControlNetUnit's
// resize_mode (.crop / .fill / .just_resize), and converts each to [3, H, W] FP32.
fn multi_normalize_control_maps_rgb_ext(maps []DecodedPixels, units []ControlNetUnit, target_w int, target_h int) ![][]f32 {
	mut all_stretch := true
	for ci in 0 .. maps.len {
		if ci < units.len && units[ci].resize_mode != .just_resize {
			all_stretch = false
			break
		}
	}
	if all_stretch {
		return multi_normalize_control_maps_rgb(maps, target_w, target_h)
	}
	if target_w <= 0 || target_h <= 0 {
		return error('generate_gpu: invalid control map target dims ${target_w}x${target_h}')
	}
	if maps.len == 0 {
		return error('generate_gpu: control maps must not be empty')
	}
	mut out := [][]f32{cap: maps.len}
	for ci, px in maps {
		rmode := if ci < units.len { units[ci].resize_mode } else { ControlResizeMode.just_resize }
		norm := qp_normalize_control_map_rgb(&px, target_w, target_h, rmode) or {
			return error('generate_gpu: control_maps[${ci}] normalize failed: ${err}')
		}
		out << rgb_hwc_u8_to_nchw_f32(norm.pixels, target_w, target_h)!
	}
	return out
}

fn multi_blend_inpaint_mask(mut rgb []u8, width int, height int, init_img &DecodedPixels, mask_img &DecodedPixels) ! {
	if init_img.pixels.len == 0 || mask_img.pixels.len == 0 {
		return error('generate_gpu: empty init_image or mask buffer')
	}
	for y in 0 .. height {
		iy := (y * init_img.height) / height
		my := (y * mask_img.height) / height
		for x in 0 .. width {
			ix := (x * init_img.width) / width
			mx := (x * mask_img.width) / width
			ipix := (iy * init_img.width + ix) * init_img.channels
			mpix := (my * mask_img.width + mx) * mask_img.channels
			m_val := multi_mask_pixel_val(mask_img.pixels, mpix, mask_img.channels)
			dst := (y * width + x) * 3
			for ch in 0 .. 3 {
				orig := f32(init_img.pixels[ipix + ch])
				gen := f32(rgb[dst + ch])
				blended := int(math.round(f64(m_val * gen + (1.0 - m_val) * orig)))
				rgb[dst + ch] = if blended < 0 {
					u8(0)
				} else if blended > 255 {
					u8(255)
				} else {
					u8(blended)
				}
			}
		}
	}
}

fn multi_blend_inpaint_mask_ext(mut rgb []u8, width int, height int, init_img &DecodedPixels, mask_img &DecodedPixels, soft_blend SoftBlendConfig) ! {
	if !soft_blend.enabled {
		multi_blend_inpaint_mask(mut rgb, width, height, init_img, mask_img)!
		return
	}
	if init_img.pixels.len == 0 || mask_img.pixels.len == 0 {
		return error('generate_gpu: empty init_image or mask buffer')
	}
	n_px := width * height
	mut raw_mask := []f32{len: n_px}
	for y in 0 .. height {
		my := (y * mask_img.height) / height
		for x in 0 .. width {
			mx := (x * mask_img.width) / width
			mpix := (my * mask_img.width + mx) * mask_img.channels
			raw_mask[y * width + x] = multi_mask_pixel_val(mask_img.pixels, mpix,
				mask_img.channels)
		}
	}
	eff_mask := compute_soft_blend_mask(raw_mask, f32(1.0), soft_blend)!
	for y in 0 .. height {
		iy := (y * init_img.height) / height
		for x in 0 .. width {
			ix := (x * init_img.width) / width
			ipix := (iy * init_img.width + ix) * init_img.channels
			m_val := eff_mask[y * width + x]
			dst := (y * width + x) * 3
			for ch in 0 .. 3 {
				orig := f32(init_img.pixels[ipix + ch])
				gen := f32(rgb[dst + ch])
				blended := int(math.round(f64(m_val * gen + (1.0 - m_val) * orig)))
				rgb[dst + ch] = if blended < 0 {
					u8(0)
				} else if blended > 255 {
					u8(255)
				} else {
					u8(blended)
				}
			}
		}
	}
}

// multi_edm_precond_in_f32 optionally scales the latent by EDM c_in before backbone dispatch.
fn multi_edm_precond_in_f32(enabled bool, sigma f32, d_in voidptr, d_scratch voidptr, lat_n64 u64, stream cuda.Stream, label string) !(voidptr, f32, f32) {
	if !enabled || sigma <= f32(0.0) {
		return d_in, f32(0.0), f32(1.0)
	}
	pc := compute_precond_coeffs(math.max(f64(sigma), 1e-6), 0.5)!
	d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_in) }, unsafe { &f32(d_in) },
		unsafe { &f32(d_scratch) }, i64(lat_n64), f32(pc.c_in), f32(0.0), stream), label)!
	return d_scratch, f32(pc.c_skip), f32(pc.c_out)
}

// multi_edm_precond_out_f32 optionally applies EDM c_skip * x + c_out * F_theta after guidance.
fn multi_edm_precond_out_f32(enabled bool, sigma f32, d_x voidptr, d_pred voidptr, d_scratch voidptr, lat_n64 u64, lat_bytes u64, c_skip f32, c_out f32, stream cuda.Stream, label string) ! {
	if !enabled || sigma <= f32(0.0) {
		return
	}
	d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_x) }, unsafe { &f32(d_pred) },
		unsafe { &f32(d_scratch) }, i64(lat_n64), c_skip, c_out, stream), label)!
	d2_check_rc(cuda.memcpy_async(d_pred, d_scratch, lat_bytes,
		cuda.cuda_memcpy_device_to_device, stream), '${label}_copy')!
}

// multi_apply_guidance_gpu delegates to qp_apply_guidance_gpu and unpatchifies
// FLUX.3 Klein 2x2 packed predictions before applying SAG (blur_contrast_guidance).
fn multi_apply_guidance_gpu(plan &WorkflowPlan, d_cond voidptr, d_uncond voidptr, d_pert voidptr, d_out voidptr, lat_n int, lat_ch int, hw int, lat_h int, lat_w int, guidance f32, need_cfg bool, rel_step int, need_patchify bool, z_channels int, d_tmp_a_bf16 voidptr, d_tmp_b_bf16 voidptr, d_tmp_f32 voidptr, mut apg_state ProjectedGuidanceState, d_pair &f64, stream cuda.Stream) ! {
	use_blur := plan.blur_contrast.scale > 0.0 && plan.blur_contrast.blur_radius > 0
	if !need_patchify || !use_blur {
		qp_apply_guidance_gpu(plan, d_cond, d_uncond, d_pert, d_out, lat_n, lat_ch, hw, lat_h,
			lat_w, guidance, need_cfg, rel_step, mut apg_state, d_pair, stream)!
		return
	}
	no_blur_plan := WorkflowPlan{
		...(*plan)
		blur_contrast: BlurContrastGuidanceConfig{}
	}
	qp_apply_guidance_gpu(&no_blur_plan, d_cond, d_uncond, d_pert, d_out, lat_n, lat_ch, hw, lat_h,
		lat_w, guidance, need_cfg, rel_step, mut apg_state, d_pair, stream)!
	enc_h := lat_h * 2
	enc_w := lat_w * 2
	multi_unpatchify_f32_via_bf16(d_out, d_tmp_f32, d_tmp_a_bf16, d_tmp_b_bf16, z_channels, enc_h,
		enc_w, stream, 'multi.sag_unpatch')!
	unp_h := qp_d2h_f32(d_tmp_f32, lat_n, stream, 'multi.sag_d2h')!
	sag_h := apply_blur_contrast_guidance_f32(unp_h, z_channels, enc_h, enc_w, plan.blur_contrast)!
	qp_h2d_f32(d_tmp_f32, sag_h, stream, 'multi.sag_h2d')!
	multi_patchify_f32_via_bf16(d_tmp_f32, d_out, d_tmp_a_bf16, d_tmp_b_bf16, z_channels, enc_h,
		enc_w, stream, 'multi.sag_repatch')!
}

fn multi_upload_control_hints(mut scope GpuBufScope, hints [][]f32, stream cuda.Stream) ![]voidptr {
	mut d_hints := []voidptr{cap: hints.len}
	for idx, h_vec in hints {
		if h_vec.len == 0 {
			return error('generate_gpu: control_hints[${idx}] is empty')
		}
		bytes := u64(h_vec.len) * u64(sizeof(f32))
		d_f32 := scope.alloc(bytes)!
		d_bf16 := scope.alloc(u64(h_vec.len) * 2)!
		multi_h2d_sync(d_f32, h_vec.data, bytes, stream, 'gen.ctrl_hint.${idx}')!
		d2_check_rc(cuda.diff_cast_bf16_f32(d_f32, d_bf16, i64(h_vec.len), 1, stream),
			'gen.ctrl_hint.cast.${idx}')!
		d_hints << d_bf16
	}
	return d_hints
}

fn multi_free_buf_opt(mut b GpuTensorBuf) {
	if b.dev_ptr != unsafe { nil } {
		cuda.free_device(b.dev_ptr)
		b = GpuTensorBuf{}
	}
}

fn multi_convert_pred_to_x0_f32(pred_type PredictionType, d_lat_f32 voidptr, d_pred_f32 voidptr, d_x0_out voidptr, lat_n64 u64, s64 f64, stream cuda.Stream) ! {
	sigma := f32(s64)
	match pred_type {
		.flow {
			d2_check_rc(cuda.diff_eps_v_to_x0_f32(unsafe { &f32(d_lat_f32) },
				unsafe { &f32(d_pred_f32) }, unsafe { &f32(d_x0_out) }, i64(lat_n64), f32(1.0),
				sigma, 2, stream), 'gen.flow_to_x0')!
		}
		.eps {
			d2_check_rc(cuda.diff_eps_v_to_x0_f32(unsafe { &f32(d_lat_f32) },
				unsafe { &f32(d_pred_f32) }, unsafe { &f32(d_x0_out) }, i64(lat_n64), f32(1.0),
				sigma, 0, stream), 'gen.eps_to_x0')!
		}
		.v_prediction {
			c_x := convert_pred_to_x0_f64([1.0], [0.0], s64, .v_prediction)!
			c_v := convert_pred_to_x0_f64([0.0], [1.0], s64, .v_prediction)!
			d2_check_rc(cuda.diff_eps_v_to_x0_f32(unsafe { &f32(d_lat_f32) },
				unsafe { &f32(d_pred_f32) }, unsafe { &f32(d_x0_out) }, i64(lat_n64), f32(c_x[0]),
				f32(-c_v[0]), 1, stream), 'gen.v_to_x0')!
		}
	}
}

fn multi_convert_pred_to_eps_f32(pred_type PredictionType, d_lat_f32 voidptr, d_pred_f32 voidptr, d_x0_tmp voidptr, d_eps_out voidptr, lat_n64 u64, s64 f64, stream cuda.Stream) ! {
	if pred_type == .eps {
		if d_eps_out != d_pred_f32 {
			bytes := checked_mul_u64(lat_n64, u64(sizeof(f32)))!
			d2_check_rc(cuda.memcpy_async(d_eps_out, d_pred_f32, bytes,
				cuda.cuda_memcpy_device_to_device, stream), 'gen.pred_to_eps.copy')!
		}
		return
	}
	multi_convert_pred_to_x0_f32(pred_type, d_lat_f32, d_pred_f32, d_x0_tmp, lat_n64, s64, stream)!
	alpha := if pred_type == .flow { f32(1.0 - s64) } else { f32(1.0) }
	d2_check_rc(cuda.diff_ddim_x0_to_eps_f32(unsafe { &f32(d_lat_f32) },
		unsafe { &f32(d_x0_tmp) }, unsafe { &f32(d_eps_out) }, i64(lat_n64), alpha, f32(s64),
		stream), 'gen.pred_to_eps')!
}

struct ResolvedLoraPlanEntry {
	unit         LoraUnit
	path         string
	parsed       ParsedLora
	has_standard bool
}

fn prepare_live_lora_entries(eng &DiffusionEngine, loras []LoraUnit, max_rows u64) !([]ResolvedLoraPlanEntry, u64) {
	mut entries := []ResolvedLoraPlanEntry{cap: loras.len}
	mut max_bytes := u64(0)
	for lu in loras {
		if lu.weight == 0.0 {
			continue
		}
		matched := match_role_asset_entry(eng.residency.list_assets(.lora), lu.name.trim_space()) or {
			return error('LoRA asset not found: ${lu.name}')
		}
		found_path := matched.path
		canonical_name := matched.name.all_before_last('.safetensors')
		parsed := parse_lora_safetensors(found_path, canonical_name)!
		mut has_standard := false
		for pair in parsed.pairs {
			if pair.format in [.kohya, .diffusers_peft] {
				has_standard = true
				need := checked_mul_u64(checked_mul_u64(max_rows, u64(pair.rank))!, u64(sizeof(f32)))!
				if need > max_bytes {
					max_bytes = need
				}
			}
		}
		entries << ResolvedLoraPlanEntry{
			unit:         lu
			path:         found_path
			parsed:       parsed
			has_standard: has_standard
		}
	}
	return entries, max_bytes
}

fn rebind_lora_shared_tmp(mut acc LiveLoraAccum, shared_tmp voidptr, shared_tmp_bytes u64) {
	p := unsafe { &f32(shared_tmp) }
	for i := 0; i < acc.flat.len; i++ {
		acc.flat[i] = GpuLoraAdapter{
			...acc.flat[i]
			tmp_rank:       p
			tmp_rank_bytes: shared_tmp_bytes
		}
	}
	for k, mut bucket in acc.by_key {
		for i := 0; i < bucket.len; i++ {
			bucket[i] = GpuLoraAdapter{
				...bucket[i]
				tmp_rank:       p
				tmp_rank_bytes: shared_tmp_bytes
			}
		}
		acc.by_key[k] = bucket
	}
}

fn multi_patchify_f32_via_bf16(d_nchw_f32 voidptr, d_tok_f32 voidptr, d_tmp_a_bf16 voidptr, d_tmp_b_bf16 voidptr, z_ch int, enc_h int, enc_w int, stream cuda.Stream, label string) ! {
	n64 := i64(z_ch) * i64(enc_h) * i64(enc_w)
	d2_check_rc(cuda.diff_cast_bf16_f32(d_nchw_f32, d_tmp_a_bf16, n64, 1, stream),
		'${label}.cast_in')!
	d2_check_rc(cuda.diff_patchify_bf16(d_tmp_a_bf16, d_tmp_b_bf16, 1, i32(z_ch), i32(enc_h),
		i32(enc_w), 2, stream), '${label}.patchify')!
	d2_check_rc(cuda.diff_cast_bf16_f32(d_tmp_b_bf16, d_tok_f32, n64, 0, stream),
		'${label}.cast_out')!
}

fn multi_unpatchify_f32_via_bf16(d_tok_f32 voidptr, d_nchw_f32 voidptr, d_tmp_a_bf16 voidptr, d_tmp_b_bf16 voidptr, z_ch int, enc_h int, enc_w int, stream cuda.Stream, label string) ! {
	n64 := i64(z_ch) * i64(enc_h) * i64(enc_w)
	d2_check_rc(cuda.diff_cast_bf16_f32(d_tok_f32, d_tmp_a_bf16, n64, 1, stream),
		'${label}.cast_in')!
	d2_check_rc(cuda.diff_unpatchify_bf16(d_tmp_a_bf16, d_tmp_b_bf16, 1, i32(z_ch), i32(enc_h),
		i32(enc_w), 2, stream), '${label}.unpatchify')!
	d2_check_rc(cuda.diff_cast_bf16_f32(d_tmp_b_bf16, d_nchw_f32, n64, 0, stream),
		'${label}.cast_out')!
}

// taylorseer_next_record_params computes (rec_order, step_gap, next_last_gap)
// for a keyframe recorded on the device TaylorSeer derivative ring buffer.
fn taylorseer_next_record_params(valid_order int, last_kf int, last_gap int, max_order int, step_idx int) !(int, int, int) {
	if step_idx < 0 || max_order < 1 || max_order > 4 {
		return error('taylorseer: invalid step_idx=${step_idx} or max_order=${max_order}')
	}
	if valid_order < 0 {
		return 0, 1, 0
	}
	gap := step_idx - last_kf
	if gap <= 0 {
		return error('taylorseer: non-increasing keyframe step ${step_idx} <= ${last_kf}')
	}
	if last_gap > 0 && gap != last_gap {
		return 1, gap, gap
	}
	next_ord := if valid_order + 1 < max_order { valid_order + 1 } else { max_order }
	return next_ord, gap, gap
}

// MultiStepCacheTracker unifies TeaCache, FBCache, TaylorSeer, and DeepCache
// state machines for multi-architecture denoising loops using the canonical
// helpers shared with Qwen-Image.
struct MultiStepCacheTracker {
mut:
	mode             StepCacheMode = .none
	cache_interval   int           = 2
	total_steps      int           = 1
	tea_cfg          ResidualCacheConfig
	tea_state        ResidualCacheState
	fb_cfg           FirstBlockCacheConfig
	fb_state         FirstBlockCacheState
	taylor_order     int
	taylor_valid_ord int = -1
	taylor_last_kf   int = -1
	taylor_last_gap  int
	taylor_elems     int
	taylor_ring      voidptr
	deep_cfg         SkipBranchCacheConfig
	deep_state       SkipBranchCacheState
}

fn (mut tr MultiStepCacheTracker) free_gpu(stream cuda.Stream) {
	if tr.taylor_ring != unsafe { nil } {
		if stream != unsafe { nil } {
			sync_stream_log(stream, 'MultiStepCacheTracker.free')
		}
		cuda.free_device(tr.taylor_ring)
		tr.taylor_ring = unsafe { nil }
	}
}

fn new_multi_step_cache_tracker(plan &WorkflowPlan, total_steps int, feature_dim int) !MultiStepCacheTracker {
	ts := if total_steps > 0 { total_steps } else { 1 }
	thresh := if plan.cache_thresh > 0.0 { f64(plan.cache_thresh) } else { 0.15 }
	interval := if plan.cache_interval > 0 { plan.cache_interval } else { 2 }
	order := if plan.cache_order >= 1 && plan.cache_order <= 4 { plan.cache_order } else { 2 }
	mut tr := MultiStepCacheTracker{
		mode:           plan.cache_mode
		cache_interval: interval
		total_steps:    ts
		tea_cfg:        ResidualCacheConfig{
			rel_l1_thresh: thresh
			poly_coeffs:   [1.0, 0.0]
			total_steps:   ts
		}
		fb_cfg:         FirstBlockCacheConfig{
			rel_l1_thresh: thresh
			total_steps:   ts
		}
		deep_cfg:       SkipBranchCacheConfig{
			total_steps:  ts
			num_branches: 1
			branch_depth: 0
			interval:     interval
		}
	}
	if plan.cache_mode == .taylorseer {
		validate_feature_forecast_cfg(FeatureForecastConfig{
			order:       order
			feature_dim: feature_dim
		})!
		tr.taylor_order = order
		tr.taylor_elems = feature_dim
	} else if plan.cache_mode == .deepcache {
		tr.deep_state = new_skip_branch_cache_state(&tr.deep_cfg)!
	}
	return tr
}

fn (mut tr MultiStepCacheTracker) try_reuse_gpu(step_idx int, d_cur_lat voidptr, d_cache_prev_x voidptr, d_cache_rel_l1 voidptr, d_cache_pair voidptr, d_cache_buf voidptr, d_out voidptr, n int, lat_bytes u64, stream cuda.Stream) !bool {
	if tr.mode == .none {
		return false
	}
	n64 := i64(n)
	match tr.mode {
		.teacache {
			mut rel_l1 := 0.0
			if !tr.tea_state.needs_force_recompute(step_idx, tr.tea_cfg) {
				d2_check_rc(cuda.diff_rel_l1_delta_f32(unsafe { &f32(d_cur_lat) },
					unsafe { &f32(d_cache_prev_x) }, n64, tr.tea_cfg.norm_eps,
					unsafe { &f32(d_cache_rel_l1) }, unsafe { &f64(d_cache_pair) }, stream),
					'multi.teacache.rel_l1')!
				rel_host := qp_d2h_f32(d_cache_rel_l1, 1, stream, 'multi.teacache.rel_l1_h')!
				rel_l1 = f64(rel_host[0])
				if !is_finite_f64(rel_l1) {
					return error('multi.teacache: non-finite relative L1 delta from GPU')
				}
			}
			should_calc := tr.tea_state.step_rel_l1(step_idx, rel_l1, false, tr.tea_cfg)!
			d2_check_rc(cuda.memcpy_async(d_cache_prev_x, d_cur_lat, lat_bytes,
				cuda.cuda_memcpy_device_to_device, stream), 'multi.teacache.save_x')!
			tr.tea_state.has_prev = true
			if !should_calc {
				d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_cur_lat) },
					unsafe { &f32(d_cache_buf) }, unsafe { &f32(d_out) }, n64, f32(1.0),
					f32(1.0), stream), 'multi.teacache.hit')!
				return true
			}
		}
		.fbcache {
			mut rel_l1 := 0.0
			if !tr.fb_state.needs_force_recompute(step_idx, tr.fb_cfg) {
				d2_check_rc(cuda.diff_rel_l1_delta_f32(unsafe { &f32(d_cur_lat) },
					unsafe { &f32(d_cache_prev_x) }, n64, tr.fb_cfg.norm_eps,
					unsafe { &f32(d_cache_rel_l1) }, unsafe { &f64(d_cache_pair) }, stream),
					'multi.fbcache.rel_l1')!
				rel_host := qp_d2h_f32(d_cache_rel_l1, 1, stream, 'multi.fbcache.rel_l1_h')!
				rel_l1 = f64(rel_host[0])
				if !is_finite_f64(rel_l1) {
					return error('multi.fbcache: non-finite relative L1 delta from GPU')
				}
			}
			dec := tr.fb_state.step_rel_l1(step_idx, rel_l1, false, tr.fb_cfg)!
			if !dec.reuse {
				d2_check_rc(cuda.memcpy_async(d_cache_prev_x, d_cur_lat, lat_bytes,
					cuda.cuda_memcpy_device_to_device, stream), 'multi.fbcache.save_x')!
			} else {
				d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_cur_lat) },
					unsafe { &f32(d_cache_buf) }, unsafe { &f32(d_out) }, n64, f32(1.0),
					f32(1.0), stream), 'multi.fbcache.hit')!
				return true
			}
		}
		.taylorseer {
			is_kf := step_idx == 0 || step_idx == tr.total_steps - 1
				|| (step_idx % tr.cache_interval == 0)
			if !is_kf && tr.taylor_valid_ord >= 0 && tr.taylor_ring != unsafe { nil } {
				delta := step_idx - tr.taylor_last_kf
				if delta < 0 {
					return error('multi.taylorseer: negative forecast delta ${delta}')
				}
				d2_check_rc(cuda.diff_taylorseer_forecast_f32(unsafe { &f32(tr.taylor_ring) },
					unsafe { &f32(d_out) }, i32(tr.taylor_valid_ord), i32(delta), n64, stream),
					'multi.taylor.forecast')!
				return true
			}
		}
		.deepcache {
			dec := tr.deep_state.begin_step(step_idx, &tr.deep_cfg)!
			if !dec.recompute {
				d2_check_rc(cuda.memcpy_async(d_out, d_cache_buf, lat_bytes,
					cuda.cuda_memcpy_device_to_device, stream), 'multi.deepcache.hit')!
				return true
			}
		}
		.none {}
	}
	return false
}

fn (mut tr MultiStepCacheTracker) store_gpu(step_idx int, d_cur_lat voidptr, d_cfg voidptr, d_cache_buf voidptr, n int, lat_bytes u64, stream cuda.Stream) ! {
	if tr.mode == .none {
		return
	}
	n64 := i64(n)
	match tr.mode {
		.teacache {
			d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_cfg) },
				unsafe { &f32(d_cur_lat) }, unsafe { &f32(d_cache_buf) }, n64, f32(1.0),
				f32(-1.0), stream), 'multi.teacache.store_gpu')!
			tr.tea_state.mark_residual_stored()!
		}
		.fbcache {
			d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_cfg) },
				unsafe { &f32(d_cur_lat) }, unsafe { &f32(d_cache_buf) }, n64, f32(1.0),
				f32(-1.0), stream), 'multi.fbcache.store_gpu')!
			tr.fb_state.mark_tail_committed()!
		}
		.taylorseer {
			if n != tr.taylor_elems {
				return error('multi.taylorseer: feature len mismatch ${n} != ${tr.taylor_elems}')
			}
			if tr.taylor_ring == unsafe { nil } {
				ring_bytes := checked_mul_u64(u64(tr.taylor_order + 1), lat_bytes)!
				tr.taylor_ring = cuda.malloc_device(ring_bytes)!
				d2_check_rc(cuda.memset_async(tr.taylor_ring, 0, ring_bytes, stream),
					'multi.taylor.zero')!
			}
			rec_order, gap, next_last_gap := taylorseer_next_record_params(tr.taylor_valid_ord,
				tr.taylor_last_kf, tr.taylor_last_gap, tr.taylor_order, step_idx)!
			d2_check_rc(cuda.diff_taylorseer_record_f32(unsafe { &f32(d_cfg) },
				unsafe { &f32(tr.taylor_ring) }, i32(rec_order), i32(gap), n64, stream),
				'multi.taylor.record')!
			if tr.taylor_last_gap > 0 && gap != tr.taylor_last_gap && tr.taylor_order >= 2 {
				off_bytes := checked_mul_u64(u64(2), lat_bytes)!
				hi_bytes := checked_mul_u64(u64(tr.taylor_order - 1), lat_bytes)!
				d2_check_rc(cuda.memset_async(gpu_ptr_add(tr.taylor_ring, off_bytes), 0,
					hi_bytes, stream), 'multi.taylor.reset_hi')!
			}
			tr.taylor_valid_ord = rec_order
			tr.taylor_last_kf = step_idx
			tr.taylor_last_gap = next_last_gap
		}
		.deepcache {
			d2_check_rc(cuda.memcpy_async(d_cache_buf, d_cfg, lat_bytes,
				cuda.cuda_memcpy_device_to_device, stream), 'multi.deepcache.store_gpu')!
			tr.deep_state.store_features(step_idx, 0, [0.0])!
		}
		.none {}
	}
}
