module core

import math
import sync.stdatomic

pub const max_workflow_stages = 8
pub const max_workflow_dim = 4096

// DecodedPixels holds a decoded image buffer in interleaved RGB/RGBA/Gray byte layout.
pub struct DecodedPixels {
pub:
	pixels   []u8
	width    int
	height   int
	channels int
	mime     string
}

// InpaintFillMode controls how masked pixels are initialized before denoising.
pub enum InpaintFillMode {
	original
	fill_blur
	latent_noise
}

// InpaintCropBox describes a pixel-space crop rectangle inside an image.
pub struct InpaintCropBox {
pub:
	x int
	y int
	w int
	h int
}

// parse_inpaint_fill_mode maps wire strings to InpaintFillMode (defaults to .original).
pub fn parse_inpaint_fill_mode(raw string) InpaintFillMode {
	return match raw.trim_space().to_lower() {
		'fill_blur', 'fill', 'blur' { .fill_blur }
		'latent_noise', 'noise' { .latent_noise }
		else { .original }
	}
}

pub fn (m InpaintFillMode) str() string {
	return match m {
		.original { 'original' }
		.fill_blur { 'fill_blur' }
		.latent_noise { 'latent_noise' }
	}
}

// VisualEditQuantileBounds stores empirical 2%-98% quantile bounds for continuous
// edit parameters (strength, cfg_scale, signed adjust delta).
pub struct VisualEditQuantileBounds {
pub:
	strength_min f32 = 0.08
	strength_max f32 = 0.96
	cfg_min      f32 = 1.5
	cfg_max      f32 = 12.0
	adjust_min   f32 = -0.85
	adjust_max   f32 = 0.85
}

// RequestExecCtx carries request-scoped cooperative cancellation, interrupt epoch,
// progress reporting, and optional monotonic deadline across diffusion stages.
// Concurrent API contract: `cancel` is safe for lock-free cross-thread writes/reads
// via AtomicVal[bool]; `progress` is invoked without holding engine locks.
pub struct RequestExecCtx {
pub mut:
	cancel      &stdatomic.AtomicVal[bool] = unsafe { nil }
	epoch       u64
	progress    fn (f32, string) = unsafe { nil }
	deadline_ns i64
}

pub fn new_request_exec_ctx(cancel &stdatomic.AtomicVal[bool], epoch u64, progress fn (f32, string), deadline_ns i64) RequestExecCtx {
	return RequestExecCtx{
		cancel:      unsafe { cancel }
		epoch:       epoch
		progress:    progress
		deadline_ns: deadline_ns
	}
}

pub fn (ctx &RequestExecCtx) is_cancelled() bool {
	if ctx == unsafe { nil } || ctx.cancel == unsafe { nil } {
		return false
	}
	mut c := unsafe { ctx.cancel }
	return c.load()
}

pub fn (ctx &RequestExecCtx) report_progress(frac f32, stage string) {
	if ctx == unsafe { nil } || ctx.progress == unsafe { nil } {
		return
	}
	ctx.progress(frac, stage)
}

pub fn (ctx &RequestExecCtx) is_expired(now_ns i64) bool {
	return ctx != unsafe { nil } && ctx.deadline_ns > 0 && now_ns >= ctx.deadline_ns
}

pub fn clamp_i(v int, lo int, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

pub fn clamp_f64(v f64, lo f64, hi f64) f64 {
	if math.is_nan(v) {
		return lo
	}
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

pub fn clamp_u8_f64(v f64) u8 {
	if v <= 0.0 || math.is_nan(v) {
		return 0
	}
	if v >= 255.0 {
		return 255
	}
	return u8(math.round(v))
}

pub fn f32_slice_to_f64(src []f32) []f64 {
	mut out := []f64{len: src.len}
	for i, v in src {
		out[i] = f64(v)
	}
	return out
}

pub fn mask_pixel_luma_f32(pixels []u8, off int, ch int) f32 {
	if ch <= 0 || off < 0 || off >= pixels.len {
		return f32(0.0)
	}
	if ch == 1 {
		return f32(pixels[off]) / f32(255.0)
	}
	if ch == 2 {
		if off + 1 >= pixels.len {
			return f32(pixels[off]) / f32(255.0)
		}
		g := f32(pixels[off]) / f32(255.0)
		a := f32(pixels[off + 1]) / f32(255.0)
		return g * a
	}
	if off + 2 >= pixels.len {
		return f32(pixels[off]) / f32(255.0)
	}
	r := f32(pixels[off])
	g := f32(pixels[off + 1])
	b := f32(pixels[off + 2])
	luma := (f32(0.299) * r + f32(0.587) * g + f32(0.114) * b) / f32(255.0)
	if ch >= 4 && off + 3 < pixels.len {
		a := f32(pixels[off + 3]) / f32(255.0)
		return luma * a
	}
	return luma
}

// validate_rescale_phi enforces finite [0.0, 1.0] bounds on CFG variance rescale phi.
pub fn validate_rescale_phi(phi f32) ! {
	if !is_finite_f32(phi) || phi < 0.0 || phi > 1.0 {
		return error('rescale_phi must be finite in [0.0, 1.0], got ${phi}')
	}
}

// WorkflowPlan is the canonical, validated, stateless execution plan produced by
// build_workflow_plan and build_edit_workflow_plan.
pub struct WorkflowPlan {
pub:
	model                string
	arch                 DiffusionArch
	prompt               string
	negative_prompt      string
	seed                 i64
	output_format        OutputFormat
	output_compression   int
	background           BackgroundMode
	response_format      string
	loras                []LoraUnit
	embeddings           []EmbeddingUnit
	t2i_adapters         []AdapterSpec
	ip_adapters          []AdapterSpec
	control_lora         []AdapterSpec
	stages               []WorkflowStage
	preset_name          string
	guidance_mode        GuidanceMode = .cfg
	rescale_phi          f32
	zero_init_steps      int
	apg_momentum         f32
	apg_norm_threshold   f32
	apg_parallel_weight  f32 = 1.0
	pag_scale            f32
	nag_scale            f32 = 1.0
	nag_tau              f32 = 1.0
	nag_alpha            f32 = 1.0
	clip_skip            int
	enforce_zero_snr     bool
	edm_precond          bool
	cache_mode           StepCacheMode = .none
	cache_thresh         f32
	cache_order          int
	cache_interval       int
	attn_backend         AttentionBackend = .fa3_bf16
	use_hadamard         bool
	quant_mode           string
	variation_seed       i64 = -1
	variation_strength   f32
	guidance_clamp       GuidanceClampConfig
	blur_contrast        BlurContrastGuidanceConfig
	spectral_balance     SpectralBalanceConfig
	soft_blend           SoftBlendConfig
	token_merge_ratio    f32
	color_match          string
	regional_zones       []PromptZone
	reference_guide      ReferenceGuideConfig
	reference_images_b64 []string
	attribute_cutoff     AttributeCutoff
	tiled_upscale        TiledUpscaleConfig
	prompt_schedule      []StepPromptEntry
	edit_quantiles       VisualEditQuantileBounds
	stateless            bool = true
}

// with_rescale_phi validates and returns a copy of plan with CFG variance rescaling set.
pub fn (p WorkflowPlan) with_rescale_phi(phi f32) !WorkflowPlan {
	validate_rescale_phi(phi)!
	return WorkflowPlan{
		...p
		rescale_phi: phi
	}
}

// ArchStrategy centralizes per-architecture static invariants and executable
// validation/alignment hooks (OCP-REG-01). Note: use_penult_clip is true ONLY
// for .sdxl and .sd35 (never .sd15, preserving final_layer_norm on clip_skip >= 2).
pub struct ArchStrategy {
pub:
	arch            DiffusionArch
	name            string
	spatial_stride  int
	pixel_stride    int
	latent_channels int
	supports_rgba   bool
	use_penult_clip bool
	is_unet         bool
	is_flux         bool
	is_qwen         bool
	lora_family     string
	controlnet_arch string
	validate_cn     fn (cn &ControlNetUnit) ! = unsafe { nil }
	stride_px_fn    fn () int                 = unsafe { nil }
}

fn arch_stride_px_16() int {
	return 16
}

fn arch_stride_px_64() int {
	return 64
}

pub fn arch_strategy(arch DiffusionArch) ArchStrategy {
	return match arch {
		.qwen_image_21 {
			ArchStrategy{
				arch:            .qwen_image_21
				name:            'qwen_image_21'
				spatial_stride:  16
				pixel_stride:    16
				latent_channels: 64
				supports_rgba:   true
				is_qwen:         true
				lora_family:     'qwen_image_21'
				controlnet_arch: 'qwen_image_21'
				validate_cn:     validate_controlnet
				stride_px_fn:    arch_stride_px_16
			}
		}
		.qwen_image_v1 {
			ArchStrategy{
				arch:            .qwen_image_v1
				name:            'qwen_image_v1'
				spatial_stride:  16
				pixel_stride:    16
				latent_channels: 16
				is_qwen:         true
				lora_family:     'qwen_image_v1'
				controlnet_arch: 'qwen_image_21'
				validate_cn:     validate_controlnet
				stride_px_fn:    arch_stride_px_16
			}
		}
		.flux1 {
			ArchStrategy{
				arch:            .flux1
				name:            'flux1'
				spatial_stride:  16
				pixel_stride:    16
				latent_channels: 16
				is_flux:         true
				lora_family:     'flux1'
				controlnet_arch: 'flux1'
				validate_cn:     validate_controlnet
				stride_px_fn:    arch_stride_px_16
			}
		}
		.flux2 {
			ArchStrategy{
				arch:            .flux2
				name:            'flux2'
				spatial_stride:  16
				pixel_stride:    16
				latent_channels: 16
				is_flux:         true
				lora_family:     'flux2'
				controlnet_arch: 'flux1'
				validate_cn:     validate_controlnet
				stride_px_fn:    arch_stride_px_16
			}
		}
		.flux3_klein {
			ArchStrategy{
				arch:            .flux3_klein
				name:            'flux3_klein'
				spatial_stride:  16
				pixel_stride:    16
				latent_channels: 128
				is_flux:         true
				lora_family:     'flux3_klein'
				controlnet_arch: 'flux1'
				validate_cn:     validate_controlnet
				stride_px_fn:    arch_stride_px_16
			}
		}
		.sd35 {
			ArchStrategy{
				arch:            .sd35
				name:            'sd35'
				spatial_stride:  16
				pixel_stride:    16
				latent_channels: 16
				use_penult_clip: true
				lora_family:     'sd35'
				controlnet_arch: 'sd35'
				validate_cn:     validate_controlnet
				stride_px_fn:    arch_stride_px_16
			}
		}
		.sdxl {
			ArchStrategy{
				arch:            .sdxl
				name:            'sdxl'
				spatial_stride:  8
				pixel_stride:    64
				latent_channels: 4
				use_penult_clip: true
				is_unet:         true
				lora_family:     'sdxl'
				controlnet_arch: 'sdxl'
				validate_cn:     validate_controlnet
				stride_px_fn:    arch_stride_px_64
			}
		}
		.sd15 {
			ArchStrategy{
				arch:            .sd15
				name:            'sd15'
				spatial_stride:  8
				pixel_stride:    64
				latent_channels: 4
				is_unet:         true
				lora_family:     'sd15'
				controlnet_arch: 'sd15'
				validate_cn:     validate_controlnet
				stride_px_fn:    arch_stride_px_64
			}
		}
	}
}

pub fn arch_pixel_stride(arch DiffusionArch) int {
	return arch.inpaint_crop_align()
}

pub fn arch_spatial_stride(arch DiffusionArch) int {
	return arch_strategy(arch).spatial_stride
}

pub fn arch_supports_rgba(arch DiffusionArch) bool {
	return arch_strategy(arch).supports_rgba
}

pub enum DiffusionArch {
	qwen_image_21
	qwen_image_v1
	flux1
	flux2
	flux3_klein
	sd35
	sdxl
	sd15
}

pub enum StageKind {
	txt2img
	img2img
	hires_refine
	inpaint
	upscale
}

pub enum ControlMode {
	balanced
	prompt_priority
	control_priority
}

pub enum ControlResizeMode {
	crop
	fill
	just_resize
}

pub enum ControlTimestepCurve {
	step
	cosine_taper
	piecewise_linear
	early_structure
	mid_detail
}

pub enum EditResizeMode {
	pad
	crop
	stretch
}

pub enum PreprocessorKind {
	none
	canny
	scribble
	sketch
	softedge
	lineart
	tile
	invert
	threshold
	depth
	openpose
	normal
	mlsd
	seg
	xdog
}

pub enum SamplerKind {
	euler
	euler_a
	heun
	dpmpp_2m
	dpmpp_2m_sde
	unipc
	ddim
}

pub enum GuidanceMode {
	cfg
	cfg_zero_star
	apg
	pag
	nag
}

pub enum StepCacheMode {
	none
	teacache
	fbcache
	taylorseer
	deepcache
}

pub enum AttentionBackend {
	fa2
	fa3_bf16
	fa3_fp8
	sage2
}

pub enum SchedulerKind {
	flow_match
	flow_match_turbo
	flow_map_klein
	karras
	ddim
	beta
	sgm_uniform
	normal
}

pub enum OutputFormat {
	png
	webp
	jpeg
}

pub enum BackgroundMode {
	opaque
	transparent
}

pub struct GuidanceClampConfig {
pub:
	enabled     bool
	percentile  f64 = 0.995
	mimic_scale f64 = 7.0
}

pub struct BlurContrastGuidanceConfig {
pub:
	scale       f64
	blur_radius int = 3
	thresh      f64 = 0.5
}

pub struct SpectralBalanceConfig {
pub:
	b1 f32 = 1.0
	b2 f32 = 1.0
	s1 f32 = 1.0
	s2 f32 = 1.0
}

pub struct SoftBlendConfig {
pub:
	enabled               bool
	schedule_bias         f32 = 1.0
	preservation_strength f32 = 0.5
	transition_contrast   f32 = 4.0
}

pub struct LoraUnit {
pub:
	name          string
	weight        f32 = 1.0
	text_weight   f32 = 1.0
	start_step    f32 = 0.0
	end_step      f32 = 1.0
	block_weights []f32
}

pub struct EmbeddingUnit {
pub:
	name   string
	weight f32 = 1.0
}

pub struct AdapterSpec {
pub:
	name       string
	path       string
	scale      f32 = 1.0
	image_b64  string
	start_step f32 = 0.0
	end_step   f32 = 1.0
}

pub struct ControlNetUnit {
pub:
	model             string
	image_b64         string
	enabled           bool              = true
	preprocessor      PreprocessorKind  = .none
	weight            f32               = 1.0
	guidance_start    f32               = 0.0
	guidance_end      f32               = 1.0
	control_mode      ControlMode       = .balanced
	resize_mode       ControlResizeMode = .crop
	threshold         u8                = 128
	invert            bool
	dilate_radius     int = 1
	low_thresh        f32 = 0.1
	high_thresh       f32 = 0.25
	blur_radius       int = 2
	preprocessor_low  f32
	preprocessor_high f32
	pixel_perfect     bool
	union_mode        string
	timestep_curve    ControlTimestepCurve = .step
	ramp_in           f32
	ramp_out          f32
}

pub struct WorkflowStage {
pub:
	kind           StageKind = .txt2img
	width          int
	height         int
	steps          int
	cfg_scale      f32
	denoise        f32           = 1.0
	sampler        SamplerKind   = .euler
	scheduler      SchedulerKind = .flow_match
	upscale_factor f32           = 1.0
	loras          []LoraUnit
	controlnets    []ControlNetUnit
}

pub struct ImageGenRequest {
pub:
	model                  string
	prompt                 string
	negative_prompt        string
	n                      int            = 1
	width                  int            = 1024
	height                 int            = 1024
	steps                  int            = 8
	cfg_scale              f32            = 1.0
	sampler                SamplerKind    = .euler
	scheduler              SchedulerKind  = .flow_match_turbo
	seed                   i64            = -1
	output_format          OutputFormat   = .png
	output_compression     int            = 90
	background             BackgroundMode = .opaque
	response_format        string         = 'b64_json'
	loras                  []LoraUnit
	embeddings             []EmbeddingUnit
	controlnets            []ControlNetUnit
	t2i_adapters           []AdapterSpec
	ip_adapters            []AdapterSpec
	control_lora           []AdapterSpec
	stages                 []WorkflowStage
	preset                 string
	return_control_preview bool
	guidance_mode          GuidanceMode = .cfg
	rescale_phi            f32
	zero_init_steps        int
	apg_momentum           f32
	apg_norm_threshold     f32
	apg_parallel_weight    f32 = 1.0
	pag_scale              f32
	nag_scale              f32 = 1.0
	nag_tau                f32 = 1.0
	nag_alpha              f32 = 1.0
	clip_skip              int
	enforce_zero_snr       bool
	edm_precond            bool
	cache_mode             StepCacheMode = .none
	cache_thresh           f32
	cache_order            int
	cache_interval         int
	attn_backend           AttentionBackend = .fa3_bf16
	use_hadamard           bool
	quant_mode             string
	variation_seed         i64 = -1
	variation_strength     f32
	guidance_clamp         GuidanceClampConfig
	blur_contrast          BlurContrastGuidanceConfig
	spectral_balance       SpectralBalanceConfig
	token_merge_ratio      f32
	color_match            string
	regional_zones         []PromptZone
	reference_guide        ReferenceGuideConfig
	reference_images_b64   []string
	attribute_cutoff       AttributeCutoff
}

pub struct TiledUpscaleConfig {
pub:
	enabled   bool
	scale     f32 = 2.0
	tile_size int = 768
	overlap   int = 96
	denoise   f32 = 0.35
	seam_pass bool
}

pub struct ImageEditRequest {
pub:
	base                     ImageGenRequest
	image_b64                string
	mask_b64                 string
	strength                 f32 = 0.75
	mask_feather             int = 4
	mask_expand              int
	invert_mask              bool
	inpaint_fill             InpaintFillMode = .original
	inpaint_full_res         bool
	inpaint_full_res_padding int = 32
	soft_blend               SoftBlendConfig
	tiled_upscale            TiledUpscaleConfig
	resize_mode              EditResizeMode = .pad
	reference_images_b64     []string
	latent_feather_px        int = -1
	paste_feather_px         int = -1
	context_expand_pixels    int
	context_expand_factor    f32
}

pub struct EncodedImage {
pub:
	data      []u8
	format    OutputFormat
	width     int
	height    int
	channels  int
	seed      i64
	mime_type string
}

pub struct PreprocessorInfo {
pub:
	kind                 PreprocessorKind
	name                 string
	description          string
	uses_gpu             bool
	needs_neural_weights bool
}

pub struct PreprocParams {
pub:
	invert            bool
	dilate_radius     int = 1
	threshold         u8  = 128
	low_thresh        f32 = 0.1
	high_thresh       f32 = 0.25
	gain              f32 = 1.0
	blur_radius       int = 2
	normal_from_depth bool
	normal_strength   f32 = 1.0
	normal_sobel      bool
	mlsd_grad_thresh  f32 = 0.08
	mlsd_min_len      f32 = 10.0
	mlsd_angle_tol    f32 = 22.5
	xdog_sigma        f32 = 0.5
	xdog_k            f32 = 1.6
	xdog_p            f32 = 19.0
	xdog_epsilon      f32 = 0.78
	xdog_phi          f32 = 10.0
}

pub interface DiffusionTextEncoder {
	encode_prompt(prompt string, negative_prompt string, embeddings []EmbeddingUnit) !([]f32, []f32, int)
	hidden_size() int
}

pub interface DiffusionBackbone {
	predict(latent []f32, sigma f32, cond []f32, cond_len int, width int, height int, controls [][]f32) ![]f32
	arch() DiffusionArch
}

pub interface DiffusionVae {
	encode(pixels []u8, width int, height int, channels int) !([]f32, int, int)
	decode(latent []f32, latent_w int, latent_h int, output_channels int) ![]u8
	spatial_factor() int
}

pub interface ControlAdapter {
	forward(control_rgb []u8, width int, height int, latent []f32, sigma f32, weight f32, mode ControlMode) ![]f32
	name() string
}

pub fn (arch DiffusionArch) spatial_stride() int {
	return arch_strategy(arch).spatial_stride
}

// inpaint_crop_align returns the pixel-space alignment required for inpaint_full_res
// crop dimensions. SD1.5/SDXL UNets downsample 3x in latent space (2^3 = 8) on top of
// an 8x VAE stride (64 px total) so skip connections match symmetrically on upsample.
pub fn (arch DiffusionArch) inpaint_crop_align() int {
	s := arch_strategy(arch)
	if s.stride_px_fn != unsafe { nil } {
		return s.stride_px_fn()
	}
	return s.pixel_stride
}

// uses_penultimate_clip reports whether clip_skip >= 2 keeps raw unnormed penultimate
// hidden states (SDXL/SD3.5) rather than applying final_layer_norm (SD1.5).
pub fn (arch DiffusionArch) uses_penultimate_clip() bool {
	return arch_strategy(arch).use_penult_clip
}

// validate_controlnet_spec validates a ControlNet unit using the architecture's
// registered ArchStrategy validator callback.
pub fn (arch DiffusionArch) validate_controlnet_spec(cn &ControlNetUnit) ! {
	s := arch_strategy(arch)
	if s.validate_cn != unsafe { nil } {
		s.validate_cn(cn)!
		return
	}
	validate_controlnet(cn)!
}

pub fn (arch DiffusionArch) latent_channels() int {
	return arch_strategy(arch).latent_channels
}

pub fn (arch DiffusionArch) supports_rgba() bool {
	return arch_strategy(arch).supports_rgba
}

pub fn (arch DiffusionArch) str() string {
	return arch_strategy(arch).name
}

pub fn parse_diffusion_arch(s string) !DiffusionArch {
	return match s.trim_space().to_lower() {
		'qwen_image_21', 'qwen-image-2.1', 'qwen_image_2_1' { .qwen_image_21 }
		'qwen_image_v1', 'qwen-image-v1', 'qwen_image' { .qwen_image_v1 }
		'flux1', 'flux.1', 'flux_1' { .flux1 }
		'flux2', 'flux.2', 'flux_2' { .flux2 }
		'flux3_klein', 'flux3', 'flux-3-klein', 'flux3-klein' { .flux3_klein }
		'sd35', 'sd3.5', 'sd_3_5' { .sd35 }
		'sdxl' { .sdxl }
		'sd15', 'sd1.5', 'sd_1_5' { .sd15 }
		else { return error('unknown diffusion architecture: ${s}') }
	}
}

pub fn (p PreprocessorKind) str() string {
	return match p {
		.none { 'none' }
		.canny { 'canny' }
		.scribble { 'scribble' }
		.sketch { 'sketch' }
		.softedge { 'softedge' }
		.lineart { 'lineart' }
		.tile { 'tile' }
		.invert { 'invert' }
		.threshold { 'threshold' }
		.depth { 'depth' }
		.openpose { 'openpose' }
		.normal { 'normal' }
		.mlsd { 'mlsd' }
		.seg { 'seg' }
		.xdog { 'xdog' }
	}
}

pub fn (s SamplerKind) str() string {
	return match s {
		.euler { 'euler' }
		.euler_a { 'euler_a' }
		.heun { 'heun' }
		.dpmpp_2m { 'dpmpp_2m' }
		.dpmpp_2m_sde { 'dpmpp_2m_sde' }
		.unipc { 'unipc' }
		.ddim { 'ddim' }
	}
}

pub fn (g GuidanceMode) str() string {
	return match g {
		.cfg { 'cfg' }
		.cfg_zero_star { 'cfg_zero_star' }
		.apg { 'apg' }
		.pag { 'pag' }
		.nag { 'nag' }
	}
}

pub fn (c StepCacheMode) str() string {
	return match c {
		.none { 'none' }
		.teacache { 'teacache' }
		.fbcache { 'fbcache' }
		.taylorseer { 'taylorseer' }
		.deepcache { 'deepcache' }
	}
}

pub fn (a AttentionBackend) str() string {
	return match a {
		.fa2 { 'fa2' }
		.fa3_bf16 { 'fa3_bf16' }
		.fa3_fp8 { 'fa3_fp8' }
		.sage2 { 'sage2' }
	}
}

pub fn parse_preprocessor_kind(s string) !PreprocessorKind {
	return match s.trim_space().to_lower() {
		'none', '' { .none }
		'canny' { .canny }
		'scribble' { .scribble }
		'sketch' { .sketch }
		'softedge', 'soft_edge' { .softedge }
		'lineart', 'line_art' { .lineart }
		'tile' { .tile }
		'invert' { .invert }
		'threshold' { .threshold }
		'depth', 'depth_midas', 'depth_anything' { .depth }
		'openpose', 'pose' { .openpose }
		'normal', 'normal_bae', 'normals' { .normal }
		'mlsd', 'line_segments' { .mlsd }
		'seg', 'segmentation', 'ade20k' { .seg }
		'xdog' { .xdog }
		else { return error('unknown preprocessor kind: ${s}') }
	}
}

pub fn parse_sampler_kind(s string) !SamplerKind {
	return match s.trim_space().to_lower() {
		'euler' { .euler }
		'euler_a', 'euler_ancestral' { .euler_a }
		'heun' { .heun }
		'dpmpp_2m', 'dpm++_2m', 'dpmpp2m' { .dpmpp_2m }
		'dpmpp_2m_sde', 'dpm++_2m_sde', 'dpmpp2msde', 'dpm++2msde' { .dpmpp_2m_sde }
		'unipc' { .unipc }
		'ddim' { .ddim }
		else { return error('unknown sampler kind: ${s}') }
	}
}

pub fn parse_guidance_mode(s string) !GuidanceMode {
	return match s.trim_space().to_lower() {
		'', 'cfg' { .cfg }
		'cfg_zero_star', 'cfg_zero', 'cfg-zero-star' { .cfg_zero_star }
		'apg' { .apg }
		'pag' { .pag }
		'nag' { .nag }
		else { return error('unknown guidance mode: ${s}') }
	}
}

pub fn parse_step_cache_mode(s string) !StepCacheMode {
	return match s.trim_space().to_lower() {
		'', 'none', 'off' { .none }
		'teacache', 'tea_cache' { .teacache }
		'fbcache', 'fb_cache', 'first_block_cache' { .fbcache }
		'taylorseer', 'taylor_seer' { .taylorseer }
		'deepcache', 'deep_cache' { .deepcache }
		else { return error('unknown cache mode: ${s}') }
	}
}

pub fn parse_attention_backend(s string) !AttentionBackend {
	return match s.trim_space().to_lower() {
		'', 'fa2' { .fa2 }
		'fa3_bf16', 'fa3' { .fa3_bf16 }
		'fa3_fp8' { .fa3_fp8 }
		'sage2', 'sage_attn_2', 'sageattn2' { .sage2 }
		else { return error('unknown attention backend: ${s}') }
	}
}

pub fn parse_scheduler_kind(s string) !SchedulerKind {
	return match s.trim_space().to_lower() {
		'flow_match', 'flowmatch' { .flow_match }
		'flow_match_turbo', 'flowmatch_turbo', 'turbo' { .flow_match_turbo }
		'flow_map_klein', 'flow_map', 'flow-map' { .flow_map_klein }
		'karras' { .karras }
		'ddim' { .ddim }
		'beta' { .beta }
		'sgm_uniform', 'sgm-uniform' { .sgm_uniform }
		'normal' { .normal }
		else { return error('unknown scheduler kind: ${s}') }
	}
}

pub fn parse_output_format(s string) !OutputFormat {
	return match s.trim_space().to_lower() {
		'png' { .png }
		'webp' { .webp }
		'jpeg', 'jpg' { .jpeg }
		else { return error('unknown output format: ${s}') }
	}
}

pub fn parse_control_mode(s string) !ControlMode {
	return match s.trim_space().to_lower() {
		'balanced' { .balanced }
		'prompt_priority', 'prompt' { .prompt_priority }
		'control_priority', 'control', 'controlnet' { .control_priority }
		else { return error('unknown control mode: ${s}') }
	}
}

pub fn (r ControlResizeMode) str() string {
	return match r {
		.crop { 'crop' }
		.fill { 'fill' }
		.just_resize { 'just_resize' }
	}
}

pub fn parse_control_resize_mode(s string) !ControlResizeMode {
	return match s.trim_space().to_lower() {
		'', 'crop', 'crop_and_resize' { .crop }
		'fill', 'resize_and_fill', 'pad' { .fill }
		'just_resize', 'resize', 'stretch' { .just_resize }
		else { return error('unknown control resize mode: ${s}') }
	}
}

pub fn parse_control_timestep_curve(s string) !ControlTimestepCurve {
	return match s.trim_space().to_lower() {
		'', 'step' { .step }
		'cosine_taper', 'cosine' { .cosine_taper }
		'piecewise_linear', 'linear' { .piecewise_linear }
		'early_structure', 'early' { .early_structure }
		'mid_detail', 'mid' { .mid_detail }
		else { return error('unknown control timestep curve: ${s}') }
	}
}

pub fn (r EditResizeMode) str() string {
	return match r {
		.pad { 'pad' }
		.crop { 'crop' }
		.stretch { 'stretch' }
	}
}

pub fn parse_edit_resize_mode(raw string) !EditResizeMode {
	return match raw.trim_space().to_lower() {
		'', 'pad', 'contain', 'pad_transparent' { .pad }
		'crop', 'cover' { .crop }
		'stretch', 'resize' { .stretch }
		else { return error('unknown edit resize mode: ${raw}') }
	}
}

pub fn is_finite_f32(v f32) bool {
	return !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
}

fn validate_dims(width int, height int, stride int, label string) ! {
	if width < 64 || width > 4096 || height < 64 || height > 4096 {
		return error('${label} dimensions ${width}x${height} out of bounds [64, 4096]')
	}
	if width % stride != 0 || height % stride != 0 {
		return error('${label} dimensions ${width}x${height} must be divisible by spatial stride ${stride}')
	}
}

fn validate_lora(u LoraUnit) ! {
	if u.name.trim_space().len == 0 {
		return error('lora name must not be empty')
	}
	if !is_finite_f32(u.weight) || u.weight < -10.0 || u.weight > 10.0 {
		return error('lora ${u.name} weight must be finite in [-10.0, 10.0]')
	}
	if !is_finite_f32(u.text_weight) || u.text_weight < -10.0 || u.text_weight > 10.0 {
		return error('lora ${u.name} text_weight must be finite in [-10.0, 10.0]')
	}
	if !is_finite_f32(u.start_step) || !is_finite_f32(u.end_step) || u.start_step < 0.0
		|| u.end_step > 1.0 || u.start_step > u.end_step {
		return error('lora ${u.name} step range must satisfy 0.0 <= start_step <= end_step <= 1.0')
	}
	for idx, bw in u.block_weights {
		if !is_finite_f32(bw) || bw < -10.0 || bw > 10.0 {
			return error('lora ${u.name} block_weights[${idx}] must be finite in [-10.0, 10.0]')
		}
	}
}

// default_union_cn_preset returns (weight, guidance_start, guidance_end) defaults
// for ControlNet Union / Pro modes.
pub fn default_union_cn_preset(mode string) (f32, f32, f32) {
	return match mode.trim_space().to_lower() {
		'canny', 'lineart', 'scribble', 'sketch', 'softedge', 'mlsd' {
			f32(0.70), f32(0.0), f32(0.70)
		}
		'depth', 'normal', 'seg', 'segment' {
			f32(0.35), f32(0.0), f32(0.65)
		}
		else {
			f32(0.40), f32(0.0), f32(0.60)
		}
	}
}

pub fn validate_controlnet(c &ControlNetUnit) ! {
	if !c.enabled {
		return
	}
	if c.model.trim_space().len == 0 {
		return error('controlnet model must not be empty')
	}
	um := c.union_mode.trim_space().to_lower()
	if um.len > 0 && um !in ['canny', 'tile', 'depth', 'blur', 'pose', 'gray', 'low_quality', 'repaint',
		'openpose', 'segment', 'seg', 'normal', 'auto', 'lineart', 'scribble', 'sketch', 'softedge',
		'mlsd'] {
		return error('controlnet ${c.model} invalid union_mode: ${c.union_mode}')
	}
	if !is_finite_f32(c.weight) || c.weight < 0.0 || c.weight > 4.0 {
		return error('controlnet ${c.model} weight must be finite in [0.0, 4.0]')
	}
	if !is_finite_f32(c.guidance_start) || !is_finite_f32(c.guidance_end) || c.guidance_start < 0.0
		|| c.guidance_end > 1.0 || c.guidance_start > c.guidance_end {
		return error('controlnet ${c.model} guidance range must satisfy 0.0 <= guidance_start <= guidance_end <= 1.0')
	}
	if !is_finite_f32(c.ramp_in) || c.ramp_in < 0.0 || c.ramp_in > 1.0 {
		return error('controlnet ${c.model} ramp_in must be finite in [0.0, 1.0]')
	}
	if !is_finite_f32(c.ramp_out) || c.ramp_out < 0.0 || c.ramp_out > 1.0 {
		return error('controlnet ${c.model} ramp_out must be finite in [0.0, 1.0]')
	}
	if c.dilate_radius < 0 || c.dilate_radius > 16 {
		return error('controlnet ${c.model} dilate_radius must be in [0, 16]')
	}
	if c.blur_radius < 0 || c.blur_radius > 32 {
		return error('controlnet ${c.model} blur_radius must be in [0, 32]')
	}
	low, high := effective_canny_thresholds(c)
	if !is_finite_f32(low) || !is_finite_f32(high) || low < 0.0 || high > 1.0 || low > high {
		return error('controlnet ${c.model} thresholds must satisfy 0.0 <= low_thresh <= high_thresh <= 1.0')
	}
}

pub fn validate_adapter_spec(a AdapterSpec, kind string) ! {
	if a.name.trim_space().len == 0 && a.path.trim_space().len == 0 {
		return error('${kind} adapter requires non-empty name or path')
	}
	if !is_finite_f32(a.scale) || a.scale < 0.0 || a.scale > 4.0 {
		return error('${kind} adapter scale must be finite in [0.0, 4.0], got ${a.scale}')
	}
	if !is_finite_f32(a.start_step) || !is_finite_f32(a.end_step) || a.start_step < 0.0
		|| a.end_step > 1.0 || a.start_step > a.end_step {
		return error('${kind} adapter step range must satisfy 0.0 <= start_step <= end_step <= 1.0')
	}
}

fn validate_spectral_balance(cfg SpectralBalanceConfig) ! {
	vals := [cfg.b1, cfg.b2, cfg.s1, cfg.s2]
	labels := ['b1', 'b2', 's1', 's2']
	for i, v in vals {
		if !is_finite_f32(v) || v < 0.0 || v > 4.0 {
			return error('spectral_balance.${labels[i]} must be finite in [0.0, 4.0], got ${v}')
		}
	}
}

pub fn validate_soft_blend_cfg(cfg SoftBlendConfig) ! {
	if !cfg.enabled {
		return
	}
	if !is_finite_f32(cfg.schedule_bias) || cfg.schedule_bias <= 0.0 || cfg.schedule_bias > 16.0 {
		return error('soft_blend.schedule_bias must be finite in (0.0, 16.0], got ${cfg.schedule_bias}')
	}
	if !is_finite_f32(cfg.preservation_strength) || cfg.preservation_strength < 0.0
		|| cfg.preservation_strength > 1.0 {
		return error('soft_blend.preservation_strength must be finite in [0.0, 1.0], got ${cfg.preservation_strength}')
	}
	if !is_finite_f32(cfg.transition_contrast) || cfg.transition_contrast < 0.0
		|| cfg.transition_contrast > 32.0 {
		return error('soft_blend.transition_contrast must be finite in [0.0, 32.0], got ${cfg.transition_contrast}')
	}
}

pub fn validate_guidance_params(req &ImageGenRequest) ! {
	validate_rescale_phi(req.rescale_phi)!
	if !is_finite_f32(req.variation_strength) || req.variation_strength < 0.0
		|| req.variation_strength > 1.0 {
		return error('variation_strength must be finite in [0.0, 1.0], got ${req.variation_strength}')
	}
	if req.guidance_clamp.enabled {
		if math.is_nan(req.guidance_clamp.percentile) || math.is_inf(req.guidance_clamp.percentile, 0)
			|| req.guidance_clamp.percentile <= 0.0 || req.guidance_clamp.percentile > 1.0 {
			return error('guidance_clamp.percentile must be finite in (0.0, 1.0], got ${req.guidance_clamp.percentile}')
		}
		if math.is_nan(req.guidance_clamp.mimic_scale)
			|| math.is_inf(req.guidance_clamp.mimic_scale, 0)
			|| req.guidance_clamp.mimic_scale < 0.0 || req.guidance_clamp.mimic_scale > 50.0 {
			return error('guidance_clamp.mimic_scale must be finite in [0.0, 50.0], got ${req.guidance_clamp.mimic_scale}')
		}
	}
	if math.is_nan(req.blur_contrast.scale) || math.is_inf(req.blur_contrast.scale, 0)
		|| req.blur_contrast.scale < 0.0 || req.blur_contrast.scale > 20.0 {
		return error('blur_contrast.scale must be finite in [0.0, 20.0], got ${req.blur_contrast.scale}')
	}
	if req.blur_contrast.blur_radius < 0 || req.blur_contrast.blur_radius > 64 {
		return error('blur_contrast.blur_radius=${req.blur_contrast.blur_radius} out of bounds [0, 64]')
	}
	if math.is_nan(req.blur_contrast.thresh) || math.is_inf(req.blur_contrast.thresh, 0)
		|| req.blur_contrast.thresh < 0.0 || req.blur_contrast.thresh > 1.0 {
		return error('blur_contrast.thresh must be finite in [0.0, 1.0], got ${req.blur_contrast.thresh}')
	}
	validate_spectral_balance(req.spectral_balance)!
	if !is_finite_f32(req.token_merge_ratio) || req.token_merge_ratio < 0.0
		|| req.token_merge_ratio > 0.7 {
		return error('token_merge_ratio must be finite in [0.0, 0.7], got ${req.token_merge_ratio}')
	}
	cm := req.color_match.trim_space().to_lower()
	if cm.len > 0 && cm !in ['none', 'histogram', 'stats', 'mkl'] {
		return error('unsupported color_match mode: ${req.color_match} (expected none, histogram, stats, or mkl)')
	}
	if !is_finite_f32(req.reference_guide.weight) || req.reference_guide.weight < 0.0
		|| req.reference_guide.weight > 1.0 {
		return error('reference_guide.weight must be finite in [0.0, 1.0], got ${req.reference_guide.weight}')
	}
	if !is_finite_f32(req.reference_guide.style_fidelity)
		|| req.reference_guide.style_fidelity < 0.0 || req.reference_guide.style_fidelity > 1.0 {
		return error('reference_guide.style_fidelity must be finite in [0.0, 1.0], got ${req.reference_guide.style_fidelity}')
	}
	validate_reference_images_b64(req.reference_images_b64)!
	if req.regional_zones.len > 0 {
		masks := build_zone_spatial_masks(req.regional_zones, 64, 64)!
		if masks.len != req.regional_zones.len {
			return error('regional zone mask count mismatch: got ${masks.len}, expected ${req.regional_zones.len}')
		}
	}
	if req.zero_init_steps < 0 || req.zero_init_steps > 100 {
		return error('zero_init_steps=${req.zero_init_steps} out of bounds [0, 100]')
	}
	if !is_finite_f32(req.apg_momentum) || req.apg_momentum < -1.0 || req.apg_momentum > 1.0 {
		return error('apg_momentum must be finite in [-1.0, 1.0], got ${req.apg_momentum}')
	}
	if !is_finite_f32(req.apg_norm_threshold) || req.apg_norm_threshold < 0.0
		|| req.apg_norm_threshold > 1000.0 {
		return error('apg_norm_threshold must be finite in [0.0, 1000.0], got ${req.apg_norm_threshold}')
	}
	if !is_finite_f32(req.apg_parallel_weight) || req.apg_parallel_weight < 0.0
		|| req.apg_parallel_weight > 2.0 {
		return error('apg_parallel_weight must be finite in [0.0, 2.0], got ${req.apg_parallel_weight}')
	}
	if !is_finite_f32(req.pag_scale) || req.pag_scale < 0.0 || req.pag_scale > 20.0 {
		return error('pag_scale must be finite in [0.0, 20.0], got ${req.pag_scale}')
	}
	if !is_finite_f32(req.nag_scale) || req.nag_scale < 1.0 || req.nag_scale > 20.0 {
		return error('nag_scale must be finite in [1.0, 20.0], got ${req.nag_scale}')
	}
	if !is_finite_f32(req.nag_tau) || req.nag_tau <= 0.0 || req.nag_tau > 20.0 {
		return error('nag_tau must be finite in (0.0, 20.0], got ${req.nag_tau}')
	}
	if !is_finite_f32(req.nag_alpha) || req.nag_alpha < 0.0 || req.nag_alpha > 1.0 {
		return error('nag_alpha must be finite in [0.0, 1.0], got ${req.nag_alpha}')
	}
	if req.clip_skip < 0 || req.clip_skip > 12 {
		return error('clip_skip=${req.clip_skip} out of bounds [0, 12]')
	}
}

pub fn validate_cache_and_attn_params(req &ImageGenRequest) ! {
	if !is_finite_f32(req.cache_thresh) || req.cache_thresh < 0.0 || req.cache_thresh > 2.0 {
		return error('cache_thresh must be finite in [0.0, 2.0], got ${req.cache_thresh}')
	}
	if req.cache_order < 0 || req.cache_order > 4 {
		return error('cache_order=${req.cache_order} out of bounds [0, 4]')
	}
	if req.cache_interval < 0 || req.cache_interval > 50 {
		return error('cache_interval=${req.cache_interval} out of bounds [0, 50]')
	}
	qm := req.quant_mode.trim_space().to_lower()
	if qm !in ['', 'exl3', 'fp8', 'svdquant'] {
		return error('unsupported quant_mode: ${req.quant_mode}')
	}
}

pub fn (req &ImageGenRequest) validate(arch DiffusionArch) ! {
	stride := arch.spatial_stride()
	if req.n < 1 || req.n > 16 {
		return error('request n=${req.n} out of bounds [1, 16]')
	}
	if req.steps < 1 || req.steps > 150 {
		return error('request steps=${req.steps} out of bounds [1, 150]')
	}
	if !is_finite_f32(req.cfg_scale) || req.cfg_scale < 0.0 || req.cfg_scale > 50.0 {
		return error('request cfg_scale must be finite in [0.0, 50.0]')
	}
	validate_dims(req.width, req.height, stride, 'request')!
	if req.output_compression < 1 || req.output_compression > 100 {
		return error('output_compression=${req.output_compression} out of bounds [1, 100]')
	}
	if req.background == .transparent && !arch.supports_rgba() {
		return error('transparent background is not supported for architecture ${arch.str()}')
	}
	rf := req.response_format.trim_space().to_lower()
	if rf != 'b64_json' && rf != 'url' && rf != 'data_uri' {
		return error('unsupported response_format: ${req.response_format}')
	}
	for l in req.loras {
		validate_lora(l)!
	}
	for e in req.embeddings {
		if e.name.trim_space().len == 0 {
			return error('embedding name must not be empty')
		}
		if !is_finite_f32(e.weight) || e.weight < -10.0 || e.weight > 10.0 {
			return error('embedding ${e.name} weight must be finite in [-10.0, 10.0]')
		}
	}
	for c in req.controlnets {
		arch.validate_controlnet_spec(&c)!
	}
	for a in req.t2i_adapters {
		validate_adapter_spec(a, 't2i_adapter')!
	}
	for a in req.ip_adapters {
		validate_adapter_spec(a, 'ip_adapter')!
	}
	for a in req.control_lora {
		validate_adapter_spec(a, 'control_lora')!
	}
	validate_guidance_params(req)!
	validate_cache_and_attn_params(req)!
	for idx, st in req.stages {
		validate_dims(st.width, st.height, stride, 'stage[${idx}]')!
		if st.steps < 1 || st.steps > 150 {
			return error('stage[${idx}] steps=${st.steps} out of bounds [1, 150]')
		}
		if !is_finite_f32(st.cfg_scale) || st.cfg_scale < 0.0 || st.cfg_scale > 50.0 {
			return error('stage[${idx}] cfg_scale must be finite in [0.0, 50.0]')
		}
		if !is_finite_f32(st.denoise) || st.denoise <= 0.0 || st.denoise > 1.0 {
			return error('stage[${idx}] denoise must be finite in (0.0, 1.0]')
		}
		if !is_finite_f32(st.upscale_factor) || st.upscale_factor < 1.0 || st.upscale_factor > 8.0 {
			return error('stage[${idx}] upscale_factor must be finite in [1.0, 8.0]')
		}
		for l in st.loras {
			validate_lora(l)!
		}
		for c in st.controlnets {
			arch.validate_controlnet_spec(&c)!
		}
	}
}

pub fn (req &ImageEditRequest) validate(arch DiffusionArch) ! {
	req.base.validate(arch)!
	if req.image_b64.trim_space().len == 0 {
		return error('image edit request requires non-empty image_b64')
	}
	if !is_finite_f32(req.strength) || req.strength <= 0.0 || req.strength > 1.0 {
		return error('image edit strength must be finite in (0.0, 1.0]')
	}
	if req.mask_feather < 0 || req.mask_feather > 128 {
		return error('image edit mask_feather=${req.mask_feather} out of bounds [0, 128]')
	}
	if req.mask_expand < -64 || req.mask_expand > 64 {
		return error('image edit mask_expand=${req.mask_expand} out of bounds [-64, 64]')
	}
	if req.inpaint_full_res_padding < 0 || req.inpaint_full_res_padding > 256 {
		return error('image edit inpaint_full_res_padding=${req.inpaint_full_res_padding} out of bounds [0, 256]')
	}
	validate_soft_blend_cfg(req.soft_blend)!
}
