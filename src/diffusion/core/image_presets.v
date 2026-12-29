// Canonical model/arch inference and auto-preset generation defaults shared
// across server routes, prompt-assist, and image-agent subsystems.
module core

pub struct ImagePresetDefaults {
pub:
	width              int           = 1024
	height             int           = 1024
	steps              int           = 8
	cfg_scale          f32           = 1.0
	sampler            SamplerKind   = .euler
	scheduler          SchedulerKind = .flow_match_turbo
	is_distilled       bool
	native_base_px     int      = 1024
	max_recommended_px int      = 2048
	stride_px          int      = 16
	valid_schedulers   []string = ['flow_match_turbo', 'flow_match']
	supports_clip_skip bool
}

fn image_name_has_any(lower string, keywords []string) bool {
	for kw in keywords {
		if lower.contains(kw) {
			return true
		}
	}
	return false
}

pub fn infer_image_arch_from_name(model_name string) string {
	n := model_name.trim_space().to_lower()
	if n.len == 0 {
		return ''
	}
	if n.contains('sdxl') {
		return 'sdxl'
	}
	if image_name_has_any(n, ['sd15', 'sd1.5', 'sd-1.5', 'sd_15']) {
		return 'sd15'
	}
	if image_name_has_any(n, ['sd35', 'sd3.5', 'sd-3.5', 'sd_35']) {
		return 'sd35'
	}
	if image_name_has_any(n, ['flux3', 'klein']) {
		return 'flux3_klein'
	}
	if image_name_has_any(n, ['flux2', 'flux.2', 'flux_2', 'flux-2']) {
		return 'flux2'
	}
	if n.contains('flux') {
		return 'flux1'
	}
	if image_name_has_any(n, ['qwen_image_v1', 'qwen-image-v1']) {
		return 'qwen_image_v1'
	}
	if n.contains('qwen') {
		return 'qwen_image_21'
	}
	return ''
}

// recommended_image_defaults returns canonical model/arch-aware generation defaults
// matching the Image Studio UI auto-preset table.
pub fn recommended_image_defaults(model_name string, arch string) ImagePresetDefaults {
	n := model_name.trim_space().to_lower()
	mut a := arch.trim_space().to_lower()
	if a.len == 0 || a == 'unknown' {
		a = infer_image_arch_from_name(n)
	}
	match a {
		'qwen_image_21', 'qwen_image_v1' {
			if image_name_has_any(n, ['turbo', 'lightning']) {
				return ImagePresetDefaults{
					width:              1024
					height:             1024
					steps:              8
					cfg_scale:          1.0
					sampler:            .euler
					scheduler:          .flow_match_turbo
					is_distilled:       true
					native_base_px:     1024
					max_recommended_px: 2048
					stride_px:          16
					valid_schedulers:   ['flow_match_turbo', 'flow_match']
					supports_clip_skip: false
				}
			}
			return ImagePresetDefaults{
				width:              1024
				height:             1024
				steps:              28
				cfg_scale:          4.0
				sampler:            .euler
				scheduler:          .flow_match
				is_distilled:       false
				native_base_px:     1024
				max_recommended_px: 2048
				stride_px:          16
				valid_schedulers:   ['flow_match_turbo', 'flow_match']
				supports_clip_skip: false
			}
		}
		'sd15' {
			if image_name_has_any(n, ['hyper', 'lightning', 'turbo', 'lcm']) {
				return ImagePresetDefaults{
					width:              512
					height:             512
					steps:              8
					cfg_scale:          2.0
					sampler:            .dpmpp_2m
					scheduler:          .karras
					is_distilled:       true
					native_base_px:     512
					max_recommended_px: 768
					stride_px:          64
					valid_schedulers:   ['karras', 'ddim']
					supports_clip_skip: true
				}
			}
			return ImagePresetDefaults{
				width:              512
				height:             512
				steps:              20
				cfg_scale:          7.0
				sampler:            .dpmpp_2m
				scheduler:          .karras
				is_distilled:       false
				native_base_px:     512
				max_recommended_px: 768
				stride_px:          64
				valid_schedulers:   ['karras', 'ddim']
				supports_clip_skip: true
			}
		}
		'sdxl' {
			if image_name_has_any(n, ['lightning', 'turbo', 'hyper', 'lcm']) {
				return ImagePresetDefaults{
					width:              1024
					height:             1024
					steps:              6
					cfg_scale:          2.0
					sampler:            .dpmpp_2m
					scheduler:          .karras
					is_distilled:       true
					native_base_px:     1024
					max_recommended_px: 1536
					stride_px:          64
					valid_schedulers:   ['karras', 'ddim']
					supports_clip_skip: true
				}
			}
			return ImagePresetDefaults{
				width:              1024
				height:             1024
				steps:              25
				cfg_scale:          7.0
				sampler:            .dpmpp_2m
				scheduler:          .karras
				is_distilled:       false
				native_base_px:     1024
				max_recommended_px: 1536
				stride_px:          64
				valid_schedulers:   ['karras', 'ddim']
				supports_clip_skip: true
			}
		}
		'flux1', 'flux2' {
			if image_name_has_any(n, ['schnell', 'turbo']) {
				return ImagePresetDefaults{
					width:              1024
					height:             1024
					steps:              4
					cfg_scale:          1.0
					sampler:            .euler
					scheduler:          .flow_match
					is_distilled:       true
					native_base_px:     1024
					max_recommended_px: 2048
					stride_px:          16
					valid_schedulers:   ['flow_match', 'flow_match_turbo']
					supports_clip_skip: false
				}
			}
			is_f2 := a == 'flux2'
			return ImagePresetDefaults{
				width:              1024
				height:             1024
				steps:              if is_f2 { 28 } else { 20 }
				cfg_scale:          if is_f2 { f32(4.0) } else { f32(3.5) }
				sampler:            .euler
				scheduler:          .flow_match
				is_distilled:       false
				native_base_px:     1024
				max_recommended_px: 2048
				stride_px:          16
				valid_schedulers:   ['flow_match', 'flow_match_turbo']
				supports_clip_skip: false
			}
		}
		'flux3_klein' {
			return ImagePresetDefaults{
				width:              1024
				height:             1024
				steps:              4
				cfg_scale:          1.0
				sampler:            .euler
				scheduler:          .flow_map_klein
				is_distilled:       true
				native_base_px:     1024
				max_recommended_px: 2048
				stride_px:          16
				valid_schedulers:   ['flow_map_klein', 'flow_match']
				supports_clip_skip: false
			}
		}
		'sd35' {
			if image_name_has_any(n, ['turbo']) {
				return ImagePresetDefaults{
					width:              1024
					height:             1024
					steps:              4
					cfg_scale:          1.0
					sampler:            .euler
					scheduler:          .flow_match
					is_distilled:       true
					native_base_px:     1024
					max_recommended_px: 2048
					stride_px:          16
					valid_schedulers:   ['flow_match', 'flow_match_turbo']
					supports_clip_skip: true
				}
			}
			return ImagePresetDefaults{
				width:              1024
				height:             1024
				steps:              28
				cfg_scale:          4.5
				sampler:            .euler
				scheduler:          .flow_match
				is_distilled:       false
				native_base_px:     1024
				max_recommended_px: 2048
				stride_px:          16
				valid_schedulers:   ['flow_match', 'flow_match_turbo']
				supports_clip_skip: true
			}
		}
		else {
			return ImagePresetDefaults{}
		}
	}
}
