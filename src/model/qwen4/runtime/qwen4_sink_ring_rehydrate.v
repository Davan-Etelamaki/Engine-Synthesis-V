// Bounded-ring SGF orbital rehydration for the opt-in main-model S+W+delta KV mode.
// Keeps peak KV bytes O(1) by slicing recalled tokens strictly inside window_slots.
module runtime

import kv.codecs
import model.qwen4.infra

pub struct SinkRingRehydrateRequest {
pub:
	conv_id          string
	system_prompt    string
	prompt           string
	window_start_pos i64
	is_followup      bool
	semantic_scores  map[string]f64
	rehydrate        ?codecs.RehydrateFn
}

pub struct SinkRingRehydrateResult {
pub:
	recalled_tokens []codecs.SgfExactToken
	live_window_cap int
	peak_kv_bytes   u64
	delta_bytes     u64
}

// rehydrate_sink_ring_for_prompt recalls and rehydrates out-of-window turns into the
// fixed recalled_cap slice inside main_sink_ring.window_slots without allocating extra KV bytes.
pub fn (mut m HostKvStager) rehydrate_sink_ring_for_prompt(req SinkRingRehydrateRequest) !SinkRingRehydrateResult {
	if !m.main_sink_ring.enabled || m.main_sink_ring.recalled_cap <= 0
		|| m.sgf_ctrl == unsafe { nil } {
		return SinkRingRehydrateResult{
			live_window_cap: m.main_sink_ring.window_slots
			peak_kv_bytes:   m.main_sink_ring_state.allocated_bytes
		}
	}
	_ = infra.validate_main_sink_ring_config(m.main_sink_ring)!
	cb := req.rehydrate or {
		return error('rehydrate_sink_ring_for_prompt: rehydrate callback required when recalled_cap > 0')
	}
	prev_bytes := m.main_sink_ring_state.allocated_bytes
	toks := m.sgf_ctrl.run_bounded_rehydrate(req.conv_id, req.prompt, req.system_prompt,
		req.window_start_pos, req.is_followup, req.semantic_scores, m.main_sink_ring.recalled_cap,
		cb)!
	delta := if m.main_sink_ring_state.allocated_bytes >= prev_bytes {
		m.main_sink_ring_state.allocated_bytes - prev_bytes
	} else {
		prev_bytes - m.main_sink_ring_state.allocated_bytes
	}
	if delta != 0 {
		return error('rehydrate_sink_ring_for_prompt: peak KV bytes mutated (delta=${delta})')
	}
	_ = m.admit_rehydrated_tokens_strict(toks)!
	return SinkRingRehydrateResult{
		recalled_tokens: toks
		live_window_cap: m.main_sink_ring.window_slots - m.main_sink_ring.recalled_cap
		peak_kv_bytes:   m.main_sink_ring_state.allocated_bytes
		delta_bytes:     delta
	}
}

// admit_rehydrated_tokens_strict enforces recalled_count <= recalled_cap fail-closed
// before replacing the model's bounded recalled token slice.
pub fn (mut m HostKvStager) admit_rehydrated_tokens_strict(tokens []codecs.SgfExactToken) !int {
	_ = infra.validate_main_sink_ring_config(m.main_sink_ring)!
	codecs.validate_recalled_admission(tokens.len, m.main_sink_ring.recalled_cap)!
	m.sink_ring_rehydrated = tokens.clone()
	return tokens.len
}

pub fn (mut m HostKvStager) sync_sink_ring_rehydrate_hook(window_start_pos i64) ! {
	if !m.main_sink_ring.enabled || m.main_sink_ring.recalled_cap <= 0 {
		return
	}
	if m.sgf_ctrl != unsafe { nil } {
		if cb := m.sink_ring_rehydrate_cb {
			if m.sink_ring_prompt.len > 0 {
				_ = m.rehydrate_sink_ring_for_prompt(SinkRingRehydrateRequest{
					conv_id:          m.sink_ring_conv_id
					system_prompt:    m.sink_ring_sys_prompt
					prompt:           m.sink_ring_prompt
					window_start_pos: window_start_pos
					is_followup:      m.sink_ring_is_followup
					semantic_scores:  m.sink_ring_sem_scores
					rehydrate:        cb
				})!
				return
			}
		}
	}
	codecs.validate_recalled_admission(m.sink_ring_rehydrated.len, m.main_sink_ring.recalled_cap)!
}
