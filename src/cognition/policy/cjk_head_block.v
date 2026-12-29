module policy

import contracts
import sync

// CJK / East-Asian token head-block (`HQ_HEAD_BLOCK`, D3-12):
// Precomputes vocabulary head-block config/flag state via L0 `src/contracts/model_vision_graph_ports.v`
// so `contracts` stays free of `os.getenv`; callers apply masks via `model.dflash` cached helpers.
pub type CjkHeadBlockConfig = contracts.CjkHeadBlockConfig

struct CjkHeadBlockEnvState {
mut:
	mu      sync.Mutex
	enabled bool
}

const cjk_head_block_env_state = &CjkHeadBlockEnvState{}

fn cjk_head_block_env_state_ref() &CjkHeadBlockEnvState {
	return unsafe { cjk_head_block_env_state }
}

pub fn set_cjk_head_block_enabled(enabled bool) {
	mut st := cjk_head_block_env_state_ref()
	st.mu.@lock()
	st.enabled = enabled
	st.mu.unlock()
}

pub fn cjk_head_block_enabled() bool {
	st := cjk_head_block_env_state_ref()
	st.mu.@lock()
	enabled := st.enabled
	st.mu.unlock()
	return enabled
}

// parse_cjk_head_block_flag parses a raw HQ_HEAD_BLOCK flag value.
// Empty/unset values return `default_enabled` so callers with distinct defaults
// (e.g. policy default false vs dflash_drafter.v default true) share one parser.
pub fn parse_cjk_head_block_flag(raw string, default_enabled bool) bool {
	val := raw.trim_space().to_lower()
	if val.len == 0 {
		return default_enabled
	}
	return val == '1' || val == 'true' || val == 'yes' || val == 'on'
}
