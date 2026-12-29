// Pure leaf image-agent client layer DTO, semantic role enum, and role inference
// shared across server.wire, server.image_agent, and server.image_agent.critic.
module wire

pub struct ImageAgentClientLayer {
pub:
	id             string
	name           string
	kind           string
	visible        bool
	opacity        f64
	blend          string
	width          int
	height         int
	active         bool
	is_base        bool
	is_base_mask   bool
	clip           bool
	has_mask       bool
	agent_layer_id string
}

pub enum AgentLayerRole {
	background
	subject
	overlay
	text
	mask
	adjustment
}

pub fn (r AgentLayerRole) str() string {
	return match r {
		.background { 'background' }
		.subject { 'subject' }
		.overlay { 'overlay' }
		.text { 'text' }
		.mask { 'mask' }
		.adjustment { 'adjustment' }
	}
}

pub fn infer_agent_layer_role(layer &ImageAgentClientLayer, canvas_w int, canvas_h int) AgentLayerRole {
	kind_low := layer.kind.trim_space().to_lower()
	name_low := layer.name.trim_space().to_lower()
	if layer.is_base_mask || kind_low == 'mask' || name_low.contains('mask') {
		return .mask
	}
	if kind_low == 'text' || name_low.contains('text') || name_low.contains('title')
		|| name_low.contains('headline') || name_low.contains('caption') {
		return .text
	}
	if kind_low == 'adjustment' || kind_low == 'filter' || name_low.contains('adjust')
		|| name_low.contains('grade') || name_low.contains('tone') || name_low.contains('lut') {
		return .adjustment
	}
	if layer.is_base || name_low.contains('background') || name_low == 'bg' {
		return .background
	}
	if kind_low == 'svg' || kind_low == 'vector' || name_low.contains('overlay')
		|| name_low.contains('logo') || name_low.contains('badge') || name_low.contains('cta')
		|| name_low.contains('watermark') || name_low.contains('frame') {
		return .overlay
	}
	if canvas_w > 0 && canvas_h > 0 && layer.width > 0 && layer.height > 0 {
		area_ratio := (f64(layer.width) * f64(layer.height)) / (f64(canvas_w) * f64(canvas_h))
		if area_ratio >= 0.85 {
			return .background
		}
	}
	return .subject
}
