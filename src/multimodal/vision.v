module multimodal

import json2
import loader
import os

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

struct C.addrinfo {
	ai_flags     int
	ai_family    int
	ai_socktype  int
	ai_protocol  int
	ai_addrlen   u32
	ai_addr      voidptr
	ai_canonname &char
	ai_next      &C.addrinfo
}

@[typedef]
struct C.posix_spawn_file_actions_t {}

struct C.pollfd {
mut:
	fd      i32
	events  i16
	revents i16
}

fn C.inet_pton(af i32, src &char, dst voidptr) i32
fn C.getaddrinfo(node &char, service &char, hints &C.addrinfo, res &&C.addrinfo) i32
fn C.freeaddrinfo(res &C.addrinfo)
fn C.getnameinfo(sa voidptr, salen u32, host &char, hostlen u32, serv &char, servlen u32, flags i32) i32
fn C.posix_spawn_file_actions_init(file_actions &C.posix_spawn_file_actions_t) i32
fn C.posix_spawn_file_actions_destroy(file_actions &C.posix_spawn_file_actions_t) i32
fn C.posix_spawn_file_actions_addopen(file_actions &C.posix_spawn_file_actions_t, fd i32, path &char, oflag i32, mode u32) i32
fn C.posix_spawn_file_actions_adddup2(file_actions &C.posix_spawn_file_actions_t, fd i32, newfd i32) i32
fn C.posix_spawn_file_actions_addclose(file_actions &C.posix_spawn_file_actions_t, fd i32) i32
fn C.posix_spawnp(pid &i32, file &char, file_actions &C.posix_spawn_file_actions_t, attrp voidptr, argv &&char, envp &&char) i32
fn C.pipe(fds &i32) i32
fn C.fcntl(fd i32, cmd i32, arg i32) i32
fn C.read(fd i32, buf voidptr, count u64) i64
fn C.close(fd i32) i32
fn C.poll(fds &C.pollfd, nfds u64, timeout i32) i32
fn C.waitpid(pid i32, status &i32, options i32) i32
fn C.kill(pid i32, sig i32) i32

pub struct ImagePatchConfig {
pub:
	enabled         bool = true
	sysmem_cache_mb int  = 2048
	patch_size      int  = 16
}

pub struct VisionTensorIndex {
pub:
	tensors            map[string]loader.TensorLoc
	patch_embed_proj   ?loader.TensorLoc
	merger_proj        ?loader.TensorLoc
	num_vision_blocks  int
	total_vision_bytes u64
}

pub fn build_vision_tensor_index(manifest loader.ModelManifest) VisionTensorIndex {
	mut idx := map[string]loader.TensorLoc{}
	mut total_bytes := u64(0)
	mut max_block := -1
	mut patch_proj := ?loader.TensorLoc(none)
	mut merger := ?loader.TensorLoc(none)

	for si, s in manifest.shards {
		for name, meta in s.tensors {
			if name.starts_with('visual.') || name.starts_with('vision_tower.')
				|| name.starts_with('model.visual.') || name.starts_with('mm_projector.')
				|| name.starts_with('vision_encoder.') || name.starts_with('patch_merger.')
				|| name.starts_with('vision_language_adapter.')
				|| name.starts_with('pre_mm_projector_norm.') {
				loc := loader.TensorLoc{
					shard_idx:   si
					shard_path:  s.path
					data_offset: s.data_offset
					meta:        meta
				}
				idx[name] = loc
				total_bytes += meta.length
				if (name.contains('patch_embed') || name.contains('patch_conv'))
					&& name.ends_with('.weight') {
					patch_proj = loc
				}
				if (name.contains('merger') || name.contains('merging_layer'))
					&& name.ends_with('.weight') {
					merger = loc
				}
				if b_pos := name.index('blocks.') {
					rest := name[b_pos + 7..]
					dot := rest.index('.') or { rest.len }
					bid := rest[..dot].int()
					if bid > max_block {
						max_block = bid
					}
				} else if l_pos := name.index('layers.') {
					rest := name[l_pos + 7..]
					dot := rest.index('.') or { rest.len }
					id_str := rest[..dot]
					if id_str.len > 0 && id_str[0] >= `0` && id_str[0] <= `9` {
						bid := id_str.int()
						if bid > max_block {
							max_block = bid
						}
					}
				}
			}
		}
	}
	return VisionTensorIndex{
		tensors:            idx
		patch_embed_proj:   patch_proj
		merger_proj:        merger
		num_vision_blocks:  if max_block >= 0 { max_block + 1 } else { 0 }
		total_vision_bytes: total_bytes
	}
}

pub fn (v &VisionTensorIndex) has_vision() bool {
	return v.tensors.len > 0
}

pub fn (v &VisionTensorIndex) find_tensor(name string) ?loader.TensorLoc {
	return v.tensors[name] or { return none }
}

pub const max_image_dim = u64(16384)
pub const max_image_pixels = u64(64) * 1024 * 1024
pub const max_http_image_bytes = 32 * 1024 * 1024
pub const max_vision_pixels_cap = 1024 * 1024

pub struct DecodedImage {
pub:
	mime     string
	width    int
	height   int
	channels int = 3
	rgb      []u8 // width * height * 3 (RGB8)
}

pub struct EncodedImageTokens {
pub:
	embeds_f16         []u16 // [num_tokens * hidden_size] FP16
	num_tokens         int
	hidden_size        int
	grid_t             int = 1
	grid_h             int
	grid_w             int
	img_hash           u64
	embeddings         []f32   // optional legacy FP32 view
	deepstack_layers   []int   // ViT block indices tapped for DeepStack injection
	deepstack_features [][]u16 // per-tap [num_tokens * hidden_size] FP16 features
}

pub struct EncodedVideoTokens {
pub:
	frames         []EncodedImageTokens
	timestamps_sec []f32
	total_tokens   int
	video_token_id int = 248057
	timestamp_tags []string
}


// ---- Vision Model Config (Qwen3-VL / Qwen4Exp / Qwen4Moe) ----

pub enum VisionAttentionMode {
	causal
	bidirectional
}

pub struct VisionModelConfig {
pub mut:
	depth                   int                 = 27
	hidden_size             int                 = 1152
	num_heads               int                 = 16
	head_dim                int                 = 72
	intermediate_size       int                 = 4304
	patch_size              int                 = 16
	temporal_patch_size     int                 = 2
	spatial_merge_size      int                 = 2
	num_position_embeddings int                 = 2304
	out_hidden_size         int                 = 2048
	rope_theta              f32                 = 10000.0
	layernorm_eps           f32                 = 1e-6
	vision_start_token_id   int                 = 248053
	vision_end_token_id     int                 = 248054
	image_token_id                  int                 = 248056
	image_break_token_id            int
	video_token_id                  int                 = 248057
	is_pixtral                      bool
	add_pre_mm_projector_layer_norm bool
	projector_gelu_tanh             bool
	min_pixels                      int                 = 65536
	max_pixels              int                 = max_vision_pixels_cap
	max_tokens              int                 // 0 = derive from max_pixels; >0 caps merged visual tokens per image
	attention_mode          VisionAttentionMode = .bidirectional
	bypass_prefix_cache     bool
	image_mean               [3]f32 = [f32(0.5), f32(0.5), f32(0.5)]!
	image_std                [3]f32 = [f32(0.5), f32(0.5), f32(0.5)]!
	key_prefix               string = 'model.visual'
	deepstack_visual_indexes []int
	alpha_mode               AlphaCompositeMode = .solid_white
}

// Compute effective (min_pixels, max_pixels) enforcing both max_vision_pixels_cap and vision.max_tokens.
pub fn effective_min_max_pixels(vcfg VisionModelConfig) (int, int) {
	ps := if vcfg.patch_size > 0 { vcfg.patch_size } else { 16 }
	merge := if vcfg.spatial_merge_size > 0 { vcfg.spatial_merge_size } else { 2 }
	factor := ps * merge
	mut max_p := if vcfg.max_pixels > 0 { vcfg.max_pixels } else { max_vision_pixels_cap }
	if max_p > max_vision_pixels_cap {
		max_p = max_vision_pixels_cap
	}
	if vcfg.max_tokens > 0 {
		token_pixel_cap := i64(vcfg.max_tokens) * i64(factor) * i64(factor)
		if token_pixel_cap < i64(max_p) {
			max_p = if token_pixel_cap < i64(factor * factor) {
				factor * factor
			} else {
				int(token_pixel_cap)
			}
		}
	}
	mut min_p := if vcfg.min_pixels > 0 { vcfg.min_pixels } else { factor * factor }
	if min_p > max_p {
		min_p = max_p
	}
	return min_p, max_p
}

// Non-causal image span-split metadata and explicit prefix-cache bypass descriptor.
pub struct ImageSpanMeta {
pub:
	start_pos       int
	num_tokens      int
	grid_t          int = 1
	grid_h          int
	grid_w          int
	img_hash        u64
	attn_mode       VisionAttentionMode = .bidirectional
	allow_split     bool
	bypass_kv_cache bool
}

// Adjust a chunked-prefill chunk boundary [chunk_start, proposed_end) so that non-causal
// (bidirectional) image spans are never split mid-span across two chunks.
// If proposed_end falls inside a non-splittable span:
//   - pull back to span.start_pos when span starts after chunk_start;
//   - extend to span_end (clamped to total_len) when the span begins at or before chunk_start.
pub fn adjust_chunk_end_for_image_spans(chunk_start int, proposed_end int, total_len int, spans []ImageSpanMeta) int {
	if total_len <= 0 || chunk_start >= total_len {
		return total_len
	}
	mut end := if proposed_end > total_len { total_len } else { proposed_end }
	if end <= chunk_start {
		return end
	}
	for _ in 0 .. spans.len + 1 {
		mut changed := false
		for sp in spans {
			if sp.allow_split || sp.num_tokens <= 0 {
				continue
			}
			sp_end := sp.start_pos + sp.num_tokens
			if sp.start_pos < end && end < sp_end {
				if sp.start_pos > chunk_start {
					end = sp.start_pos
				} else {
					end = if sp_end > total_len { total_len } else { sp_end }
				}
				changed = true
				break
			}
		}
		if !changed {
			break
		}
	}
	return end
}

// Explicit multimodal prefix-cache bypass guard: returns true if any image span opts out
// of KV prefix caching or if the caller/backend enforces bypass for multimodal prompts.
pub fn should_bypass_prefix_cache(spans []ImageSpanMeta, force_bypass_multimodal bool) bool {
	if spans.len == 0 {
		return false
	}
	if force_bypass_multimodal {
		return true
	}
	for sp in spans {
		if sp.bypass_kv_cache {
			return true
		}
	}
	return false
}

fn json_int(m map[string]json2.Any, key string, fallback int) int {
	v := m[key] or { return fallback }
	res := v.int()
	if res == 0 && v.str() != '0' {
		return fallback
	}
	return res
}

fn json_f32(m map[string]json2.Any, key string, fallback f32) f32 {
	v := m[key] or { return fallback }
	res := f32(v.f64())
	if res == 0.0 && v.str() != '0' && v.str() != '0.0' {
		return fallback
	}
	return res
}

fn json_f32_arr3(m map[string]json2.Any, key string, fallback [3]f32) [3]f32 {
	v := m[key] or { return fallback }
	arr := v.as_array()
	if arr.len < 3 {
		return fallback
	}
	return [f32(arr[0].f64()), f32(arr[1].f64()), f32(arr[2].f64())]!
}

fn json_bool(m map[string]json2.Any, key string, fallback bool) bool {
	v := m[key] or { return fallback }
	match v {
		bool {
			return v
		}
		string {
			s := v.trim_space().to_lower()
			if s == 'true' || s == '1' {
				return true
			}
			if s == 'false' || s == '0' {
				return false
			}
			return fallback
		}
		else {
			return v.bool()
		}
	}
}

// Apply Pixtral defaults for fields that were not overridden by config.json / preprocessor_config.json.
fn apply_pixtral_defaults(mut cfg VisionModelConfig) {
	def := VisionModelConfig{}
	if cfg.vision_start_token_id == def.vision_start_token_id {
		cfg.vision_start_token_id = 0
	}
	if cfg.image_token_id == def.image_token_id {
		cfg.image_token_id = 10
	}
	if cfg.image_break_token_id == def.image_break_token_id {
		cfg.image_break_token_id = 12
	}
	if cfg.vision_end_token_id == def.vision_end_token_id {
		cfg.vision_end_token_id = 13
	}
	if cfg.patch_size == def.patch_size {
		cfg.patch_size = 14
	}
	if cfg.temporal_patch_size == def.temporal_patch_size {
		cfg.temporal_patch_size = 1
	}
	if cfg.layernorm_eps == def.layernorm_eps {
		cfg.layernorm_eps = f32(1e-5)
	}
	if cfg.image_mean == def.image_mean {
		cfg.image_mean = [f32(0.48145466), f32(0.4578275), f32(0.40821073)]!
	}
	if cfg.image_std == def.image_std {
		cfg.image_std = [f32(0.26862954), f32(0.26130258), f32(0.27577711)]!
	}
}

fn validate_vision_model_config(cfg VisionModelConfig, source string) {
	if cfg.hidden_size <= 0 {
		panic('vision config (${source}): hidden_size must be > 0, got ${cfg.hidden_size}')
	}
	if cfg.num_heads <= 0 {
		panic('vision config (${source}): num_heads must be > 0, got ${cfg.num_heads}')
	}
	if cfg.hidden_size % cfg.num_heads != 0 {
		panic('vision config (${source}): hidden_size (${cfg.hidden_size}) not divisible by num_heads (${cfg.num_heads})')
	}
	if cfg.depth <= 0 {
		panic('vision config (${source}): depth must be > 0, got ${cfg.depth}')
	}
	if cfg.intermediate_size <= 0 {
		panic('vision config (${source}): intermediate_size must be > 0, got ${cfg.intermediate_size}')
	}
	if cfg.patch_size <= 0 {
		panic('vision config (${source}): patch_size must be > 0, got ${cfg.patch_size}')
	}
	if cfg.temporal_patch_size <= 0 {
		panic('vision config (${source}): temporal_patch_size must be > 0, got ${cfg.temporal_patch_size}')
	}
	if cfg.spatial_merge_size <= 0 {
		panic('vision config (${source}): spatial_merge_size must be > 0, got ${cfg.spatial_merge_size}')
	}
	if cfg.layernorm_eps <= 0.0 {
		panic('vision config (${source}): layernorm_eps must be > 0, got ${cfg.layernorm_eps}')
	}
}

pub fn load_vision_model_config(model_dir string, fallback_out_hidden int) VisionModelConfig {
	mut cfg := VisionModelConfig{}
	if fallback_out_hidden > 0 {
		cfg.out_hidden_size = fallback_out_hidden
	}
	cfg_path := os.join_path(model_dir, 'config.json')
	if raw_cfg := os.read_file(cfg_path) {
		if parsed := json2.decode[json2.Any](raw_cfg) {
			root := parsed.as_map()
			cfg.vision_start_token_id = json_int(root, 'vision_start_token_id', cfg.vision_start_token_id)
			cfg.image_token_id = json_int(root, 'image_token_id', cfg.image_token_id)
			cfg.image_break_token_id = json_int(root, 'image_break_token_id', cfg.image_break_token_id)
			img_end_root := json_int(root, 'image_end_token_id', cfg.vision_end_token_id)
			cfg.vision_end_token_id = json_int(root, 'vision_end_token_id', img_end_root)
			cfg.video_token_id = json_int(root, 'video_token_id', cfg.video_token_id)
			if vc_any := root['vision_config'] {
				vc := vc_any.as_map()
				cfg.depth = json_int(vc, 'depth', cfg.depth)
				cfg.hidden_size = json_int(vc, 'hidden_size', cfg.hidden_size)
				cfg.num_heads = json_int(vc, 'num_heads', cfg.num_heads)
				cfg.intermediate_size = json_int(vc, 'intermediate_size', cfg.intermediate_size)
				cfg.patch_size = json_int(vc, 'patch_size', cfg.patch_size)
				cfg.temporal_patch_size = json_int(vc, 'temporal_patch_size', cfg.temporal_patch_size)
				cfg.spatial_merge_size = json_int(vc, 'spatial_merge_size', cfg.spatial_merge_size)
				cfg.num_position_embeddings = json_int(vc, 'num_position_embeddings', cfg.num_position_embeddings)
				cfg.out_hidden_size = json_int(vc, 'out_hidden_size', cfg.out_hidden_size)
				cfg.rope_theta = json_f32(vc, 'rope_theta', cfg.rope_theta)
				cfg.layernorm_eps = json_f32(vc, 'layernorm_eps', cfg.layernorm_eps)
				cfg.image_break_token_id = json_int(vc, 'image_break_token_id', cfg.image_break_token_id)
				img_end_vc := json_int(vc, 'image_end_token_id', cfg.vision_end_token_id)
				cfg.vision_end_token_id = json_int(vc, 'vision_end_token_id', img_end_vc)
				mt := json_int(vc, 'max_tokens', json_int(vc, 'vision_max_tokens', cfg.max_tokens))
				if mt > 0 {
					cfg.max_tokens = mt
				}
				if ds_any := vc['deepstack_visual_indexes'] {
					ds_arr := ds_any.as_array()
					mut ds_idxs := []int{cap: ds_arr.len}
					for item in ds_arr {
						idx := item.int()
						if idx >= 0 && idx !in ds_idxs {
							ds_idxs << idx
						}
					}
					ds_idxs.sort()
					cfg.deepstack_visual_indexes = ds_idxs
				}
			}
		}
	}
	validate_vision_model_config(cfg, model_dir)
	cfg.head_dim = cfg.hidden_size / cfg.num_heads

	params_path := os.join_path(model_dir, 'params.json')
	if raw_params := os.read_file(params_path) {
		if parsed := json2.decode[json2.Any](raw_params) {
			root := parsed.as_map()
			if ve_any := root['vision_encoder'] {
				ve := ve_any.as_map()
				cfg.is_pixtral = true
				cfg.key_prefix = 'vision_encoder'
				cfg.hidden_size = json_int(ve, 'hidden_size', 2048)
				cfg.intermediate_size = json_int(ve, 'intermediate_size', 6144)
				cfg.depth = json_int(ve, 'num_hidden_layers', json_int(ve, 'depth', 30))
				nh_ve := json_int(ve, 'num_attention_heads', json_int(ve, 'num_heads', 16))
				cfg.num_heads = if nh_ve > 0 { nh_ve } else { 16 }
				ps_ve := json_int(ve, 'patch_size', 14)
				cfg.patch_size = if ps_ve > 0 { ps_ve } else { 14 }
				tp_ve := json_int(ve, 'temporal_patch_size', 1)
				cfg.temporal_patch_size = if tp_ve > 0 { tp_ve } else { 1 }
				sm_ve := json_int(ve, 'spatial_merge_size', 2)
				cfg.spatial_merge_size = if sm_ve > 0 { sm_ve } else { 2 }
				img_sz := json_int(ve, 'image_size', 1540)
				if img_sz > 0 {
					cfg.max_pixels = img_sz * img_sz
				}
				cfg.rope_theta = json_f32(ve, 'rope_theta', 10000.0)
				cfg.layernorm_eps = json_f32(ve, 'layernorm_eps', json_f32(ve, 'norm_eps', f32(1e-5)))
				cfg.out_hidden_size = json_int(ve, 'out_hidden_size', cfg.out_hidden_size)
				cfg.vision_start_token_id = json_int(ve, 'vision_start_token_id', json_int(root, 'vision_start_token_id', 0))
				cfg.image_token_id = json_int(ve, 'image_token_id', json_int(root, 'image_token_id', 10))
				cfg.image_break_token_id = json_int(ve, 'image_break_token_id', json_int(root, 'image_break_token_id', 12))
				img_end := json_int(ve, 'image_end_token_id', json_int(root, 'image_end_token_id', 13))
				cfg.vision_end_token_id = json_int(ve, 'vision_end_token_id', json_int(root, 'vision_end_token_id', img_end))
				cfg.add_pre_mm_projector_layer_norm = json_bool(ve, 'add_pre_mm_projector_layer_norm', json_bool(root, 'add_pre_mm_projector_layer_norm', true))
				cfg.projector_gelu_tanh = json_bool(ve, 'projector_gelu_tanh', json_bool(ve, 'projector_gelu_tanh_approximate', json_bool(root, 'projector_gelu_tanh', json_bool(root, 'projector_gelu_tanh_approximate', true))))
				clip_mean := [f32(0.48145466), f32(0.4578275), f32(0.40821073)]!
				clip_std := [f32(0.26862954), f32(0.26130258), f32(0.27577711)]!
				cfg.image_mean = json_f32_arr3(ve, 'image_mean', clip_mean)
				cfg.image_std = json_f32_arr3(ve, 'image_std', clip_std)
				mt := json_int(ve, 'max_tokens', json_int(ve, 'vision_max_tokens', cfg.max_tokens))
				if mt > 0 {
					cfg.max_tokens = mt
				}
				validate_vision_model_config(cfg, params_path)
				cfg.head_dim = cfg.hidden_size / cfg.num_heads
			}
		}
	}

	pp_path := os.join_path(model_dir, 'preprocessor_config.json')
	if raw_pp := os.read_file(pp_path) {
		if parsed := json2.decode[json2.Any](raw_pp) {
			pp := parsed.as_map()
			ps_pp := json_int(pp, 'patch_size', cfg.patch_size)
			if ps_pp > 0 {
				cfg.patch_size = ps_pp
			}
			tp_pp := json_int(pp, 'temporal_patch_size', cfg.temporal_patch_size)
			if tp_pp > 0 {
				cfg.temporal_patch_size = tp_pp
			}
			sm_pp := json_int(pp, 'merge_size', cfg.spatial_merge_size)
			if sm_pp > 0 {
				cfg.spatial_merge_size = sm_pp
			}
			cfg.image_mean = json_f32_arr3(pp, 'image_mean', cfg.image_mean)
			cfg.image_std = json_f32_arr3(pp, 'image_std', cfg.image_std)
			if sz_any := pp['size'] {
				sz := sz_any.as_map()
				se := json_int(sz, 'shortest_edge', cfg.min_pixels)
				le := json_int(sz, 'longest_edge', cfg.max_pixels)
				if se > 0 {
					cfg.min_pixels = se
				}
				if le > 0 {
					cfg.max_pixels = if le < max_vision_pixels_cap { le } else { max_vision_pixels_cap }
				}
			}
		}
	}
	if cfg.max_pixels > max_vision_pixels_cap {
		cfg.max_pixels = max_vision_pixels_cap
	}
	if cfg.min_pixels > cfg.max_pixels {
		cfg.min_pixels = cfg.max_pixels
	}
	validate_vision_model_config(cfg, model_dir)
	return cfg
}

// ---- IEEE-754 FP16 / BF16 Host Conversions ----

pub fn f32_to_f16_bits(v f32) u16 {
	bits := unsafe { *(&u32(&v)) }
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF) - 127
	mant := bits & 0x007FFFFF
	if exp == 128 {
		// Inf or NaN
		if mant != 0 {
			return sign | 0x7E00
		}
		return sign | 0x7C00
	}
	if exp > 15 {
		// Overflow -> saturate to max finite FP16 (65504)
		return sign | 0x7BFF
	}
	if exp >= -14 {
		// Normal FP16 with round-to-nearest-even
		h_exp := u32(exp + 15)
		round_bit := (mant >> 12) & 1
		sticky := if (mant & 0x0FFF) != 0 { u32(1) } else { u32(0) }
		mut h_mant := mant >> 13
		if round_bit != 0 && (sticky != 0 || (h_mant & 1) != 0) {
			h_mant++
			if h_mant == 0x400 {
				h_mant = 0
				if h_exp + 1 >= 31 {
					return sign | 0x7BFF
				}
				return sign | u16(((h_exp + 1) << 10))
			}
		}
		return sign | u16((h_exp << 10) | h_mant)
	}
	if exp >= -24 {
		// Subnormal FP16
		shift := u32(-14 - exp)
		full_mant := mant | 0x00800000
		h_mant := full_mant >> (shift + 13)
		return sign | u16(h_mant)
	}
	return sign
}

pub fn f16_bits_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := u32((h >> 10) & 0x1F)
	mant := u32(h & 0x03FF)
	mut out := u32(0)
	if exp == 0 {
		if mant == 0 {
			out = sign
		} else {
			mut m := mant
			mut e := i32(-14)
			for (m & 0x0400) == 0 {
				m <<= 1
				e--
			}
			m &= 0x03FF
			out = sign | (u32(e + 127) << 23) | (m << 13)
		}
	} else if exp == 31 {
		out = sign | 0x7F800000 | (mant << 13)
	} else {
		out = sign | ((exp + 112) << 23) | (mant << 13)
	}
	return unsafe { *(&f32(&out)) }
}

pub fn bf16_bits_to_f32(b u16) f32 {
	out := u32(b) << 16
	return unsafe { *(&f32(&out)) }
}

