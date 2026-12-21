module cognition

import json2
import math

pub const max_req_loop_passes = 4

pub struct LoopLatentConfig {
pub:
	share_base_kv     bool = true
	stage_window      int  = 256
	early_exit_margin f32  = 0.85
}

pub fn (cfg &LoopLatentConfig) should_reuse_base_kv(pass int) bool {
	return cfg.share_base_kv && pass > 0
}

pub struct LoopDecision {
pub:
	passes          int
	use_loop_cd     bool
	enable_thinking bool
}

pub struct LoopCDState {
pub:
	max_passes   int = 1
	min_passes   int = 1
	delta_thresh f32 = 0.02
	conf_thresh  f32 = 0.92
pub mut:
	credits      f32
	passes_run   int
	early_exited bool
}

pub fn new_loop_cd_state(max_passes int, min_passes int, delta_thresh f32, conf_thresh f32) LoopCDState {
	mp := if max_passes > 0 { max_passes } else { 1 }
	minp := if min_passes > 0 && min_passes <= mp { min_passes } else { 1 }
	return LoopCDState{
		max_passes:   mp
		min_passes:   minp
		delta_thresh: delta_thresh
		conf_thresh:  conf_thresh
		credits:      f32(mp - 1)
	}
}

// Credit-based early-exit decision after executing `pass_idx` (0-based).
// Returns true if another recurrent loop pass should run.
pub fn (mut s LoopCDState) should_continue(pass_idx int, delta_norm f32, top_prob f32) bool {
	s.passes_run = pass_idx + 1
	if s.passes_run < s.min_passes {
		return true
	}
	if s.passes_run >= s.max_passes {
		return false
	}
	// Converged hidden state and high confidence -> exit early without spending more passes.
	if delta_norm <= s.delta_thresh && top_prob >= s.conf_thresh {
		s.early_exited = true
		return false
	}
	// Uncertain tokens keep more credit; confident tokens burn credit faster.
	clamped_prob := if top_prob < 0.0 {
		f32(0.0)
	} else if top_prob > 1.0 {
		f32(1.0)
	} else {
		top_prob
	}
	cost := if clamped_prob >= s.conf_thresh {
		f32(1.0)
	} else {
		f32(0.5) + clamped_prob * f32(0.5)
	}
	s.credits -= cost
	if s.credits < 0.0 {
		s.early_exited = true
		return false
	}
	return true
}

pub struct LoopRouter {
pub:
	global_passes        int = 1
	looped_enabled       bool
	default_delta_thresh f32 = 0.02
	default_conf_thresh  f32 = 0.92
}

pub fn new_loop_router(global_passes int, looped_enabled bool) LoopRouter {
	mut gp := if global_passes > 0 { global_passes } else { 1 }
	if gp > max_req_loop_passes {
		gp = max_req_loop_passes
	}
	return LoopRouter{
		global_passes:  gp
		looped_enabled: looped_enabled
	}
}

// Resolve per-request loop passes (T=1/T=2+), honoring explicit request overrides over global config
// while clamping req_loop_passes to max_req_loop_passes.
pub fn (r &LoopRouter) resolve(enable_thinking bool, req_loop_passes int, req_use_loop_cd ?bool) LoopDecision {
	if req_loop_passes > 0 {
		clamped := if req_loop_passes > max_req_loop_passes {
			max_req_loop_passes
		} else {
			req_loop_passes
		}
		use_cd := req_use_loop_cd or { clamped >= 2 }
		return LoopDecision{
			passes:          clamped
			use_loop_cd:     use_cd
			enable_thinking: enable_thinking
		}
	}
	if !r.looped_enabled {
		// Non-looped checkpoints have no recurrent seam: default enable_thinking
		// only toggles reasoning parsing, not loop iterations.
		return LoopDecision{
			passes:          1
			use_loop_cd:     false
			enable_thinking: enable_thinking
		}
	}
	base_passes := if r.looped_enabled && r.global_passes < 2 { 2 } else { r.global_passes }
	mut dec := route_loop_passes(enable_thinking, base_passes)
	if override_cd := req_use_loop_cd {
		dec = LoopDecision{
			passes:          dec.passes
			use_loop_cd:     override_cd
			enable_thinking: dec.enable_thinking
		}
	}
	return dec
}

pub fn (r &LoopRouter) new_cd_state(dec LoopDecision) LoopCDState {
	min_p := if dec.use_loop_cd { 1 } else { dec.passes }
	return new_loop_cd_state(dec.passes, min_p, r.default_delta_thresh, r.default_conf_thresh)
}

pub fn route_loop_passes(enable_thinking bool, default_passes int) LoopDecision {
	if !enable_thinking {
		return LoopDecision{
			passes:          1
			use_loop_cd:     false
			enable_thinking: false
		}
	}
	mut passes := if default_passes > 1 { default_passes } else { 2 }
	if passes > max_req_loop_passes {
		passes = max_req_loop_passes
	}
	return LoopDecision{
		passes:          passes
		use_loop_cd:     passes >= 2
		enable_thinking: true
	}
}

pub enum ThinkingAction {
	continue_gen
	inject_soft_warn
	force_close_think
	loop_abort
}

// Engine-native elastic thinking tier ladder configuration.
// Starts at tiers[0] and promotes mid-stream strictly before warn1 based on
// live uncertainty signals (confidence, chosen-token NLL, or backtrack cues)
// without resetting or breaking the KV prefix cache.
pub struct AdaptiveThinkConfig {
pub:
	tiers      [4]int = [2048, 4096, 12288, 32768]!
	tier_count int    = 4
	warn1_pct  int    = 60
	warn1_max  int    = 32768
	warn2_pct  int    = 85
	conf_thr   f32    = 0.38
	nll_thr    f32    = 0.70
	cue_thr    int    = 2
}

pub struct AdaptiveThinkState {
pub:
	cfg AdaptiveThinkConfig
pub mut:
	tier_idx       int
	promotions     int
	cue_count      int
	last_conf      f32 = 1.0
	last_nll       f32
	last_nll_valid bool
	max_budget_cap int
	kv_reset_count int
}

pub fn new_adaptive_think_state(cfg AdaptiveThinkConfig, max_budget_cap int) AdaptiveThinkState {
	mut eff_cfg := cfg
	mut tc := eff_cfg.tier_count
	if tc <= 0 || tc > 4 {
		tc = 4
	}
	return AdaptiveThinkState{
		cfg:            AdaptiveThinkConfig{
			tiers:      eff_cfg.tiers
			tier_count: tc
			warn1_pct:  if eff_cfg.warn1_pct > 0 && eff_cfg.warn1_pct < 100 { eff_cfg.warn1_pct } else { 60 }
			warn1_max:  if eff_cfg.warn1_max > 0 { eff_cfg.warn1_max } else { 32768 }
			warn2_pct:  if eff_cfg.warn2_pct > 0 && eff_cfg.warn2_pct < 100 { eff_cfg.warn2_pct } else { 85 }
			conf_thr:   eff_cfg.conf_thr
			nll_thr:    eff_cfg.nll_thr
			cue_thr:    if eff_cfg.cue_thr > 0 { eff_cfg.cue_thr } else { 2 }
		}
		tier_idx:       0
		max_budget_cap: if max_budget_cap > 0 { max_budget_cap } else { 0 }
	}
}

pub fn (s &AdaptiveThinkState) current_budget() int {
	idx := if s.tier_idx < 0 {
		0
	} else if s.tier_idx >= s.cfg.tier_count {
		s.cfg.tier_count - 1
	} else {
		s.tier_idx
	}
	b := s.cfg.tiers[idx]
	if s.max_budget_cap > 0 && b > s.max_budget_cap {
		return s.max_budget_cap
	}
	return b
}

pub fn (s &AdaptiveThinkState) warn1_threshold() int {
	b := s.current_budget()
	if b <= 0 {
		return 0
	}
	w := b * s.cfg.warn1_pct / 100
	if s.cfg.warn1_max > 0 && w > s.cfg.warn1_max {
		return s.cfg.warn1_max
	}
	return w
}

pub fn (s &AdaptiveThinkState) warn2_threshold() int {
	b := s.current_budget()
	if b <= 0 {
		return 0
	}
	return b * s.cfg.warn2_pct / 100
}

// Promotion is permitted strictly before warn1 so post-warning wrap-up is never undone.
pub fn (s &AdaptiveThinkState) can_promote(think_tokens int, warned_1 bool) bool {
	if warned_1 {
		return false
	}
	if s.tier_idx + 1 >= s.cfg.tier_count {
		return false
	}
	w1 := s.warn1_threshold()
	return w1 > 0 && think_tokens < w1
}

@[inline]
fn is_cue_word_char(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `0` && b <= `9`) || b == `_`
}

fn contains_word_boundary(haystack string, needle string) bool {
	if needle.len == 0 || haystack.len < needle.len {
		return false
	}
	mut from := 0
	for {
		idx := haystack.index_after(needle, from) or { return false }
		left_ok := idx == 0 || !is_cue_word_char(haystack[idx - 1])
		end := idx + needle.len
		right_ok := end >= haystack.len || !is_cue_word_char(haystack[end])
		if left_ok && right_ok {
			return true
		}
		from = idx + 1
	}
	return false
}

pub fn has_adaptive_backtrack_cue(tok_text string) bool {
	if tok_text.len == 0 {
		return false
	}
	low := tok_text.to_lower()
	return contains_word_boundary(low, 'wait') || contains_word_boundary(low, 'let me reconsider')
		|| contains_word_boundary(low, 'actually') || contains_word_boundary(low, 'hmm')
		|| contains_word_boundary(low, 'hold on') || contains_word_boundary(low, 'reconsider')
}

// Observe live uncertainty signals and promote tier in-place strictly before warn1
// without resetting or invalidating the KV prefix cache.
pub fn (mut s AdaptiveThinkState) observe_signals(think_tokens int, warned_1 bool, tok_text string, conf f32, has_conf bool, chosen_nll f32, nll_valid bool) bool {
	if has_adaptive_backtrack_cue(tok_text) {
		s.cue_count++
	}
	if has_conf && !math.is_nan(f64(conf)) && !math.is_inf(f64(conf), 0) {
		s.last_conf = conf
	}
	s.last_nll_valid = nll_valid && !math.is_nan(f64(chosen_nll)) && !math.is_inf(f64(chosen_nll), 0)
	if s.last_nll_valid {
		s.last_nll = chosen_nll
	}
	enough_cues := s.cue_count >= s.cfg.cue_thr
	if !s.can_promote(think_tokens, warned_1) {
		if !warned_1 && !has_conf && enough_cues && s.tier_idx + 1 < s.cfg.tier_count {
			s.tier_idx++
			s.promotions++
			s.cue_count = 0
			return true
		}
		return false
	}
	low_conf := has_conf && !math.is_nan(f64(conf)) && !math.is_inf(f64(conf), 0)
		&& conf < s.cfg.conf_thr
	high_nll := s.last_nll_valid && chosen_nll > s.cfg.nll_thr
	if low_conf || high_nll || enough_cues {
		s.tier_idx++
		s.promotions++
		if enough_cues {
			s.cue_count = 0
		}
		return true
	}
	return false
}

// Numerically stable log-sum-exp chosen-token NLL with bounded-vocab `in_cand` guard.
// Returns (0.0, false) whenever `!in_cand`, `cand_logits` is empty, or any logit is non-finite.
pub fn compute_chosen_token_nll(chosen_logit f32, cand_logits []f32, in_cand bool) (f32, bool) {
	if !in_cand || cand_logits.len == 0 {
		return f32(0.0), false
	}
	c_val := f64(chosen_logit)
	if math.is_nan(c_val) || math.is_inf(c_val, 0) {
		return f32(0.0), false
	}
	mut max_l := f64(cand_logits[0])
	if math.is_nan(max_l) || math.is_inf(max_l, 0) {
		return f32(0.0), false
	}
	for i := 1; i < cand_logits.len; i++ {
		v := f64(cand_logits[i])
		if math.is_nan(v) || math.is_inf(v, 0) {
			return f32(0.0), false
		}
		if v > max_l {
			max_l = v
		}
	}
	mut sum_exp := 0.0
	for x in cand_logits {
		sum_exp += math.exp(f64(x) - max_l)
	}
	if sum_exp <= 0.0 || math.is_nan(sum_exp) || math.is_inf(sum_exp, 0) {
		return f32(0.0), false
	}
	lse := max_l + math.log(sum_exp)
	mut nll := lse - c_val
	if math.is_nan(nll) || math.is_inf(nll, 0) {
		return f32(0.0), false
	}
	if nll < 0.0 {
		nll = 0.0
	}
	return f32(nll), true
}

// Clean Auto KV prefix preservation gate: returns false whenever any forced warn/wrap/loop
// intervention occurred (`first_forced_at >= 0`) or generation hit length truncation
// (`finish_reason == 'length'`), preventing post-decode state from overwriting or
// collapsing the clean pre-turn KV prefix cache.
pub fn should_keep_decoded_stream(first_forced_at int, finish_reason string) bool {
	if first_forced_at >= 0 {
		return false
	}
	if finish_reason == 'length' {
		return false
	}
	return true
}

// Compute soft thinking landing budget as `max_tokens - effective_answer_reserve`
// without imposing any ceiling on the answer phase when thinking finishes early.
pub fn compute_auto_thinking_budget(max_tokens int, answer_reserve int) int {
	if max_tokens <= 0 {
		return 0
	}
	mut reserve := answer_reserve
	if reserve <= 0 {
		q := max_tokens / 4
		reserve = if q < 256 { q } else { 256 }
		if reserve < 16 && max_tokens >= 32 {
			reserve = 16
		}
	}
	avail := max_tokens - reserve
	return if avail > 0 { avail } else { 0 }
}

// Effective answer token limit after thinking ends: an early-ending think phase
// leaves the entire remaining `max_tokens - think_tokens_used` budget for the answer
// (never artificially clamped to `answer_reserve`).
pub fn effective_answer_token_limit(max_tokens int, think_tokens_used int) int {
	if max_tokens <= 0 {
		return 0
	}
	used := if think_tokens_used > 0 { think_tokens_used } else { 0 }
	rem := max_tokens - used
	return if rem > 0 { rem } else { 0 }
}

// Guardrail verifying rejected optimizations stay OFF by default:
// - `answer_temp` unset (< 0) or uniform (1.0)
// - `DRAFT_CONFIDENCE` unset (empty) so vcap stays active
pub fn verify_rejected_optimizations_off(answer_temp f32, draft_confidence_env string) bool {
	temp_ok := answer_temp < f32(0.0) || math.abs(f64(answer_temp) - 1.0) < 1e-6
	draft_conf_off := draft_confidence_env.trim_space().len == 0
	return temp_ok && draft_conf_off
}

pub struct ThinkingBudgetConfig {
pub:
	enable_thinking       bool = true
	budget_tokens         int
	effort                string
	think_temperature     f32 = -1.0
	answer_temperature    f32 = -1.0
	auto_think_landing    bool
	answer_reserve_tokens int
}

pub fn effort_to_budget_tokens(effort string) (int, bool) {
	match effort.trim_space().to_lower() {
		'none', 'off', 'disabled' { return 0, true }
		'minimal' { return 256, true }
		'low' { return 1024, true }
		'medium', 'med' { return 4096, true }
		'high' { return 12288, true }
		'xhigh', 'max', 'maximum' { return 32768, true }
		'auto', 'adaptive' { return 2048, true }
		else { return -1, false }
	}
}

pub fn clamp_thinking_budget_for_max_tokens(budget int, max_tokens int, explicit_reserve int) int {
	if budget <= 0 || max_tokens <= 0 {
		return budget
	}
	avail := compute_auto_thinking_budget(max_tokens, explicit_reserve)
	if avail <= 0 {
		return 0
	}
	return if budget > avail { avail } else { budget }
}

// Unified multi-client thinking budget parser (D3-10): parses all 12 client fields
// across OpenAI, Anthropic, vLLM, Qwen, DeepSeek, Gemini, and Ollama payloads,
// resolves all 7 effort levels, and clamps thinking budget against short `max_tokens`
// so an answer reserve is always preserved.
pub fn parse_thinking_budget_request(req_json string, default_budget int, max_tokens int) ThinkingBudgetConfig {
	mut enable_thinking := true
	mut budget := default_budget
	mut effort := ''
	mut think_temp := f32(-1.0)
	mut answer_temp := f32(-1.0)
	mut auto_landing := false
	mut answer_reserve := 0

	trimmed := req_json.trim_space()
	if trimmed.len > 0 {
		if decoded := json2.decode[json2.Any](trimmed) {
			if decoded is map[string]json2.Any {
				root := decoded as map[string]json2.Any
				// 1. enable_thinking & chat_template_kwargs.enable_thinking
				if et := root['enable_thinking'] {
					if et is bool {
						enable_thinking = et
					}
				}
				if ctk := root['chat_template_kwargs'] {
					if ctk is map[string]json2.Any {
						if et := (ctk as map[string]json2.Any)['enable_thinking'] {
							if et is bool {
								enable_thinking = et
							}
						}
					}
				}
				// 2. reasoning_effort / reasoning.{effort,max_tokens,enabled}
				if re := root['reasoning_effort'] {
					effort = re.str().trim_space().to_lower()
				}
				if r_any := root['reasoning'] {
					if r_any is map[string]json2.Any {
						rm := r_any as map[string]json2.Any
						if re := rm['effort'] {
							effort = re.str().trim_space().to_lower()
						}
						if mt := rm['max_tokens'] {
							if v := json_any_to_int(mt) {
								budget = v
							}
						}
						if en := rm['enabled'] {
							if en is bool {
								enable_thinking = en
							}
						}
					}
				}
				// 3. Anthropic thinking.{type,budget_tokens}
				if th_any := root['thinking'] {
					if th_any is map[string]json2.Any {
						thm := th_any as map[string]json2.Any
						if tt := thm['type'] {
							tts := tt.str().trim_space().to_lower()
							if tts == 'disabled' {
								enable_thinking = false
								budget = 0
							} else if tts == 'enabled' {
								enable_thinking = true
							} else if tts == 'adaptive' {
								enable_thinking = true
								effort = 'auto'
							}
						}
						if bt := thm['budget_tokens'] {
							if v := json_any_to_int(bt) {
								budget = v
							}
						}
					}
				}
				// 4. Flat budget fields: thinking_budget, budget_tokens, max_thinking_tokens, think_budget
				for bk in ['thinking_budget', 'budget_tokens', 'max_thinking_tokens', 'think_budget'] {
					if bv := root[bk] {
						if v := json_any_to_int(bv) {
							budget = v
						}
					}
				}
				// 5. Temperatures & landing & answer reserve
				if tt := root['think_temperature'] {
					if f := json_any_to_f64(tt) {
						think_temp = f32(f)
					}
				}
				if at := root['answer_temperature'] {
					if f := json_any_to_f64(at) {
						answer_temp = f32(f)
					}
				}
				if al := root['auto_think_landing'] {
					if al is bool {
						auto_landing = al
					}
				}
				if ar := root['answer_reserve_tokens'] {
					if v := json_any_to_int(ar) {
						if v > 0 {
							answer_reserve = v
						}
					}
				}
			}
		}
	}

	if effort.len > 0 {
		eb, ok := effort_to_budget_tokens(effort)
		if ok {
			if eb == 0 {
				enable_thinking = false
				budget = 0
			} else if budget <= 0 {
				budget = eb
			}
		}
	}
	if !enable_thinking {
		budget = 0
	} else {
		budget = clamp_thinking_budget_for_max_tokens(budget, max_tokens, answer_reserve)
	}
	return ThinkingBudgetConfig{
		enable_thinking:       enable_thinking
		budget_tokens:         budget
		effort:                effort
		think_temperature:     think_temp
		answer_temperature:    answer_temp
		auto_think_landing:    auto_landing
		answer_reserve_tokens: answer_reserve
	}
}

pub struct ThinkingBudgetController {
pub mut:
	in_thinking           bool
	think_tokens          int
	budget_tokens         int
	effort                string
	think_temp            f32 = -1.0
	answer_temp           f32 = -1.0
	auto_think_landing    bool
	landing_active        bool
	landing_window        int = 64
	auto_tier             int
	accept_ema            f32 = 0.6
	warned_1              bool
	warned_2              bool
	closed                bool
	loop_aborted          bool
	loop_guard            OutputLoopGuard
	adaptive_enabled      bool
	adaptive              AdaptiveThinkState = new_adaptive_think_state(AdaptiveThinkConfig{}, 0)
	first_forced_at       int                = -1
	answer_reserve_tokens int
}

pub fn new_thinking_budget_controller(budget_tokens int, effort string, answer_temp f32, start_in_thinking bool) ThinkingBudgetController {
	eff := effort.trim_space().to_lower()
	is_auto := eff == 'auto' || eff == 'adaptive'
	adaptive_st := new_adaptive_think_state(AdaptiveThinkConfig{}, 0)
	mut bt := budget_tokens
	if is_auto && bt <= 0 {
		bt = adaptive_st.current_budget()
	}
	return ThinkingBudgetController{
		in_thinking:      start_in_thinking
		budget_tokens:    bt
		effort:           eff
		answer_temp:      answer_temp
		auto_tier:        0
		accept_ema:       f32(0.6)
		adaptive_enabled: is_auto
		adaptive:         adaptive_st
		first_forced_at:  -1
	}
}

pub fn new_thinking_budget_controller_from_config(cfg ThinkingBudgetConfig, start_in_thinking bool) ThinkingBudgetController {
	mut ctrl := new_thinking_budget_controller(cfg.budget_tokens, cfg.effort, cfg.answer_temperature,
		start_in_thinking && cfg.enable_thinking)
	ctrl.think_temp = cfg.think_temperature
	ctrl.auto_think_landing = cfg.auto_think_landing
	ctrl.answer_reserve_tokens = cfg.answer_reserve_tokens
	return ctrl
}

fn has_backtracking_cue(tok_text string) bool {
	return has_adaptive_backtrack_cue(tok_text)
}

fn is_natural_landing_boundary(tok_text string) bool {
	return tok_text.contains('\n\n') || tok_text.ends_with('.\n') || tok_text.ends_with('. ')
		|| tok_text == '.' || tok_text.ends_with('!\n') || tok_text.ends_with('?\n')
}

fn (mut c ThinkingBudgetController) mark_forced_if_unset() {
	if c.first_forced_at < 0 {
		idx := if c.think_tokens > 0 { c.think_tokens - 1 } else { 0 }
		c.first_forced_at = idx
	}
}

pub fn (mut c ThinkingBudgetController) evaluate_budget_action(tok_text string) ThinkingAction {
	eff_budget := c.budget_tokens
	if eff_budget > 0 {
		if c.think_tokens >= eff_budget {
			c.closed = true
			c.in_thinking = false
			c.mark_forced_if_unset()
			return .force_close_think
		}
		// autoThinkLanding: inside the landing window, close cleanly at the first natural sentence/paragraph break.
		if c.auto_think_landing {
			lw := if c.landing_window > 0 { c.landing_window } else { 64 }
			land_start := if eff_budget > lw { eff_budget - lw } else { eff_budget * 85 / 100 }
			if c.think_tokens >= land_start {
				c.landing_active = true
				if is_natural_landing_boundary(tok_text) {
					c.closed = true
					c.in_thinking = false
					c.mark_forced_if_unset()
					return .force_close_think
				}
			}
		}
		warn2_thr := if c.adaptive_enabled {
			c.adaptive.warn2_threshold()
		} else {
			(eff_budget * 95 + 99) / 100
		}
		warn1_thr := if c.adaptive_enabled {
			c.adaptive.warn1_threshold()
		} else {
			(eff_budget * 80 + 99) / 100
		}
		if !c.warned_2 && warn2_thr > 0 && c.think_tokens >= warn2_thr {
			c.warned_2 = true
			c.mark_forced_if_unset()
			return .inject_soft_warn
		}
		if !c.warned_1 && warn1_thr > 0 && c.think_tokens >= warn1_thr {
			c.warned_1 = true
			c.mark_forced_if_unset()
			return .inject_soft_warn
		}
	}
	return .continue_gen
}

fn last_think_open_index(tok_text string) int {
	a := tok_text.last_index('<think>') or { -1 }
	b := tok_text.last_index('[THINK]') or { -1 }
	return if a > b { a } else { b }
}

fn last_think_close_index(tok_text string) int {
	a := tok_text.last_index('</think>') or { -1 }
	b := tok_text.last_index('[/THINK]') or { -1 }
	return if a > b { a } else { b }
}

// Observe a decoded thinking token together with live uncertainty signals
// (token confidence and chosen-token NLL). Promotes adaptive tiers strictly
// before warn1 without resetting the KV prefix cache.
pub fn (mut c ThinkingBudgetController) observe_token_with_signals(tok_text string, draft_accepted bool, conf f32, has_conf bool, chosen_nll f32, nll_valid bool) ThinkingAction {
	open_idx := last_think_open_index(tok_text)
	close_idx := last_think_close_index(tok_text)
	if close_idx >= 0 && close_idx >= open_idx {
		c.in_thinking = false
		c.closed = true
		return .continue_gen
	}
	if open_idx >= 0 && open_idx > close_idx {
		c.in_thinking = true
		return .continue_gen
	}
	if !c.in_thinking {
		return .continue_gen
	}

	c.think_tokens++
	sample := if draft_accepted { f32(1.0) } else { f32(0.0) }
	c.accept_ema = c.accept_ema * f32(0.9) + sample * f32(0.1)

	if c.adaptive_enabled {
		mut promoted := c.adaptive.observe_signals(c.think_tokens, c.warned_1, tok_text, conf,
			has_conf, chosen_nll, nll_valid)
		if !promoted && !has_conf && !nll_valid && c.accept_ema < f32(0.35)
			&& c.adaptive.can_promote(c.think_tokens, c.warned_1) {
			c.adaptive.tier_idx++
			c.adaptive.promotions++
			c.accept_ema = f32(0.6)
			promoted = true
		}
		if promoted {
			c.auto_tier = c.adaptive.tier_idx
			tier_budget := c.adaptive.current_budget()
			if tier_budget > c.budget_tokens {
				c.budget_tokens = tier_budget
			}
			if c.warned_1 && c.think_tokens < c.adaptive.warn1_threshold() {
				c.warned_1 = false
			}
			if c.warned_2 && c.think_tokens < c.adaptive.warn2_threshold() {
				c.warned_2 = false
			}
		}
	}

	return c.evaluate_budget_action(tok_text)
}

pub fn (mut c ThinkingBudgetController) observe_token(tok_text string, draft_accepted bool) ThinkingAction {
	open_idx := last_think_open_index(tok_text)
	close_idx := last_think_close_index(tok_text)
	if close_idx >= 0 && close_idx >= open_idx {
		c.in_thinking = false
		c.closed = true
		return .continue_gen
	}
	if open_idx >= 0 && open_idx > close_idx {
		c.in_thinking = true
		return .continue_gen
	}
	if !c.in_thinking {
		return .continue_gen
	}

	c.think_tokens++
	sample := if draft_accepted { f32(1.0) } else { f32(0.0) }
	c.accept_ema = c.accept_ema * f32(0.9) + sample * f32(0.1)

	if (c.effort == 'auto' || c.effort == 'adaptive') && c.adaptive.can_promote(c.think_tokens, c.warned_1) {
		low_accept := c.accept_ema < f32(0.35)
		if low_accept || has_backtracking_cue(tok_text) {
			c.adaptive.tier_idx++
			c.adaptive.promotions++
			c.auto_tier = c.adaptive.tier_idx
			tier_budget := c.adaptive.current_budget()
			if tier_budget > c.budget_tokens {
				c.budget_tokens = tier_budget
			}
			if low_accept {
				c.accept_ema = f32(0.6)
			}
		}
	}

	return c.evaluate_budget_action(tok_text)
}

pub fn (mut c ThinkingBudgetController) observe_token_with_id(tok_id u32, tok_text string, draft_accepted bool) ThinkingAction {
	if c.loop_guard.push_and_check(tok_id) {
		c.loop_aborted = true
		c.in_thinking = false
		c.closed = true
		c.mark_forced_if_unset()
		return .loop_abort
	}
	return c.observe_token(tok_text, draft_accepted)
}

pub fn (c &ThinkingBudgetController) soft_warn_text() string {
	if c.warned_2 {
		pct := if c.adaptive_enabled { c.adaptive.cfg.warn2_pct } else { 95 }
		return '\n\n[Thinking budget ${pct}% reached; finish reasoning and provide the final answer or the next tool call now.]\n'
	}
	pct := if c.adaptive_enabled { c.adaptive.cfg.warn1_pct } else { 80 }
	return '\n\n[Thinking budget ${pct}% reached; begin wrapping up reasoning for the final answer or the next tool call.]\n'
}

pub fn (c &ThinkingBudgetController) force_close_text() string {
	return '\n</think>\n\n'
}

pub fn (c &ThinkingBudgetController) effective_temperature(base_temp f32) f32 {
	if c.in_thinking && c.think_temp >= f32(0.0) {
		return c.think_temp
	}
	if !c.in_thinking && c.answer_temp >= f32(0.0) {
		return c.answer_temp
	}
	return base_temp
}
