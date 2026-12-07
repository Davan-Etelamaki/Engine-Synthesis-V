module cognition

pub struct LoopDecision {
pub:
	passes          int
	use_loop_cd     bool
	enable_thinking bool
}

pub fn route_loop_passes(enable_thinking bool, default_passes int) LoopDecision {
	if !enable_thinking {
		return LoopDecision{
			passes: 1
			use_loop_cd: false
			enable_thinking: false
		}
	}
	passes := if default_passes > 1 { default_passes } else { 2 }
	return LoopDecision{
		passes: passes
		use_loop_cd: passes >= 2
		enable_thinking: true
	}
}

pub fn is_valid_tool_boundary(tail string) bool {
	trimmed := tail.trim_space()
	return trimmed.len == 0 || trimmed.starts_with('<parameter=') || trimmed.starts_with('</function>') || trimmed.starts_with('</tool_call>')
}
