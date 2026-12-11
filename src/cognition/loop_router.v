module cognition

import json2
import math
import tokenizer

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
	tiers      [4]int = [1024, 4096, 12288, 32768]!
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

pub fn has_adaptive_backtrack_cue(tok_text string) bool {
	if tok_text.len == 0 {
		return false
	}
	low := tok_text.to_lower()
	return low.contains('wait') || low.contains('let me reconsider') || low.contains('actually')
		|| low.contains('hmm') || low.contains('hold on') || low.contains('reconsider')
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
	if !s.can_promote(think_tokens, warned_1) {
		return false
	}
	low_conf := has_conf && !math.is_nan(f64(conf)) && !math.is_inf(f64(conf), 0)
		&& conf < s.cfg.conf_thr
	high_nll := s.last_nll_valid && chosen_nll > s.cfg.nll_thr
	enough_cues := s.cue_count >= s.cfg.cue_thr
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
		'auto', 'adaptive' { return 1024, true }
		else { return -1, false }
	}
}

fn clamp_thinking_budget_for_max_tokens(budget int, max_tokens int, explicit_reserve int) int {
	if budget <= 0 || max_tokens <= 0 {
		return budget
	}
	mut reserve := explicit_reserve
	if reserve <= 0 {
		q := max_tokens / 4
		reserve = if q < 256 { q } else { 256 }
		if reserve < 16 && max_tokens >= 32 {
			reserve = 16
		}
	}
	avail := max_tokens - reserve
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

// Observe a decoded thinking token together with live uncertainty signals
// (token confidence and chosen-token NLL). Promotes adaptive tiers strictly
// before warn1 without resetting the KV prefix cache.
pub fn (mut c ThinkingBudgetController) observe_token_with_signals(tok_text string, draft_accepted bool, conf f32, has_conf bool, chosen_nll f32, nll_valid bool) ThinkingAction {
	open_idx := tok_text.last_index('<think>') or { -1 }
	close_idx := tok_text.last_index('</think>') or { -1 }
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
		}
	}

	return c.evaluate_budget_action(tok_text)
}

pub fn (mut c ThinkingBudgetController) observe_token(tok_text string, draft_accepted bool) ThinkingAction {
	open_idx := tok_text.last_index('<think>') or { -1 }
	close_idx := tok_text.last_index('</think>') or { -1 }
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

// ===== D3-11: Multi-modal repetition/loop guard + semantic tool-call loop guard =====

pub struct OutputLoopGuard {
pub mut:
	window     []u32
	ext_window []u32
	text_tail  string
	last_cause string
}

fn check_token_period_repeat(buf []u32, min_p int, max_p int, min_reps int) bool {
	n := buf.len
	if n < min_p * min_reps {
		return false
	}
	hi := if n / min_reps < max_p { n / min_reps } else { max_p }
	for p := min_p; p <= hi; p++ {
		base := n - p
		mut matched := true
		for rep := 1; rep < min_reps; rep++ {
			off := base - rep * p
			for i := 0; i < p; i++ {
				if buf[off + i] != buf[base + i] {
					matched = false
					break
				}
			}
			if !matched {
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}

// Multi-modal token loop guard:
// - Short periods 1..7 repeated >= 6 consecutive times (1..1 repeated >= 8 times)
// - Medium periods 8..32 repeated >= 3 consecutive times
// - Long periods 33..96 repeated >= 2 consecutive times (in 256-token extended window)
// Preserves `window.len <= 128` invariant for callers inspecting `g.window`.
pub fn (mut g OutputLoopGuard) push_and_check(tok u32) bool {
	if g.window.len >= 128 {
		g.window.delete(0)
	}
	g.window << tok
	if g.ext_window.len >= 256 {
		g.ext_window.delete(0)
	}
	g.ext_window << tok

	if check_token_period_repeat(g.window, 1, 1, 8) {
		g.last_cause = 'short_period_1'
		return true
	}
	if check_token_period_repeat(g.window, 2, 7, 6) {
		g.last_cause = 'short_period_2_7'
		return true
	}
	if check_token_period_repeat(g.window, 8, 32, 3) {
		g.last_cause = 'medium_period_8_32'
		return true
	}
	if check_token_period_repeat(g.ext_window, 33, 96, 2) {
		g.last_cause = 'long_period_33_96'
		return true
	}
	return false
}

// Pure-V LZ77-style compressibility ratio estimator on `s` (proxy for zlib ratio).
// Returns compressed_bytes / raw_bytes in (0.0, 1.0]. Highly repetitive text scores < 0.25.
pub fn estimate_compression_ratio(s string) f32 {
	n := s.len
	if n == 0 {
		return f32(1.0)
	}
	mut compressed := 0
	mut i := 0
	for i < n {
		mut best_len := 0
		win_start := if i > 256 { i - 256 } else { 0 }
		for j := win_start; j < i; j++ {
			mut k := 0
			for i + k < n && k < 64 && s[j + k] == s[i + k] {
				k++
			}
			if k > best_len {
				best_len = k
			}
		}
		if best_len >= 4 {
			compressed += 2 // (dist, len) backreference token
			i += best_len
		} else {
			compressed++
			i++
		}
	}
	return f32(compressed) / f32(n)
}

// Text-level multi-modal loop guard:
// 1. 64-char sliding window: fires if the trailing 64-byte slice appears >= 3 times in the recent 2048-byte tail.
// 2. Compression ratio: fires if the trailing 512 bytes compress to ratio < 0.22 (catches slightly mutated/numbered loops).
pub fn (mut g OutputLoopGuard) push_text_and_check(chunk string) bool {
	if chunk.len == 0 {
		return false
	}
	g.text_tail += chunk
	if g.text_tail.len > 2048 {
		g.text_tail = g.text_tail[g.text_tail.len - 2048..]
	}
	if g.text_tail.len >= 192 {
		needle := g.text_tail[g.text_tail.len - 64..]
		mut count := 0
		mut pos := 0
		for pos + 64 <= g.text_tail.len {
			if idx := g.text_tail.index_after(needle, pos) {
				count++
				if count >= 3 {
					g.last_cause = 'window_64_repeat'
					return true
				}
				pos = idx + 1
			} else {
				break
			}
		}
	}
	if g.text_tail.len >= 256 {
		sample := if g.text_tail.len > 512 {
			g.text_tail[g.text_tail.len - 512..]
		} else {
			g.text_tail
		}
		if estimate_compression_ratio(sample) < f32(0.22) {
			g.last_cause = 'low_compression_ratio'
			return true
		}
	}
	return false
}

// Multi-turn semantic tool-call loop guard (D3-11): detects repeated identical
// tool invocations `(name, canonical_args)` and alternating ping-pong loops (`A->B->A->B->A->B`).
pub struct ToolCallLoopGuard {
pub:
	max_identical int = 3
	window_size   int = 8
pub mut:
	recent_sigs []string
	last_cause  string
}

pub fn new_tool_call_loop_guard(max_identical int, window_size int) ToolCallLoopGuard {
	return ToolCallLoopGuard{
		max_identical: if max_identical > 1 { max_identical } else { 3 }
		window_size:   if window_size > 2 { window_size } else { 8 }
	}
}

pub fn (mut g ToolCallLoopGuard) reset() {
	g.recent_sigs = []string{}
	g.last_cause = ''
}

pub fn (mut g ToolCallLoopGuard) record_raw_and_check(name string, args_json string) bool {
	canon_args := canonicalize_json_preserve_order(args_json)
	sig := '${name.trim_space().to_lower()}:${canon_args}'
	if g.recent_sigs.len >= g.window_size {
		g.recent_sigs.delete(0)
	}
	g.recent_sigs << sig
	mut count := 0
	for s in g.recent_sigs {
		if s == sig {
			count++
		}
	}
	if count >= g.max_identical {
		g.last_cause = 'identical_tool_call_loop'
		return true
	}
	// Alternating ping-pong loop: A, B, A, B, A, B
	n := g.recent_sigs.len
	if n >= 6 {
		a := g.recent_sigs[n - 2]
		b := g.recent_sigs[n - 1]
		if a != b && g.recent_sigs[n - 4] == a && g.recent_sigs[n - 3] == b
			&& g.recent_sigs[n - 6] == a && g.recent_sigs[n - 5] == b {
			g.last_cause = 'ping_pong_tool_call_loop'
			return true
		}
	}
	return false
}

pub fn (mut g ToolCallLoopGuard) record_and_check(tc ParsedToolCall) bool {
	args_json := normalize_tool_args_json(tc.args, '')
	return g.record_raw_and_check(tc.name, args_json)
}

// Unified LoopGuard combining token/text multi-modal output repetition detection
// and semantic tool-call loop detection.
pub struct LoopGuard {
pub mut:
	output OutputLoopGuard
	tools  ToolCallLoopGuard = new_tool_call_loop_guard(3, 8)
}

pub fn new_loop_guard() LoopGuard {
	return LoopGuard{
		output: OutputLoopGuard{}
		tools:  new_tool_call_loop_guard(3, 8)
	}
}

pub fn (mut g LoopGuard) check_token(tok u32, text_chunk string) bool {
	if g.output.push_and_check(tok) {
		return true
	}
	return g.output.push_text_and_check(text_chunk)
}

pub fn (mut g LoopGuard) check_tool_call(tc ParsedToolCall) bool {
	return g.tools.record_and_check(tc)
}

// History loop-collapse (D3-11): collapses consecutive identical assistant messages in
// conversation history into a single message with a `[repeated N times]` marker.
pub fn collapse_history_loops(msgs []tokenizer.ChatMessage) []tokenizer.ChatMessage {
	mut out := []tokenizer.ChatMessage{cap: msgs.len}
	mut i := 0
	for i < msgs.len {
		m := msgs[i]
		if m.role == 'assistant' && m.tool_calls.len == 0 && m.content.trim_space().len > 0 {
			mut j := i + 1
			for j < msgs.len && msgs[j].role == 'assistant' && msgs[j].tool_calls.len == 0
				&& msgs[j].content == m.content {
				j++
			}
			reps := j - i
			if reps > 1 {
				out << tokenizer.ChatMessage{
					role:              m.role
					content:           '${m.content}\n[collapsed ${reps} identical assistant turns]'
					reasoning_content: m.reasoning_content
					tool_calls:        m.tool_calls
					tool_call_id:      m.tool_call_id
					name:              m.name
					images:            m.images
				}
				i = j
				continue
			}
		}
		out << m
		i++
	}
	return out
}

// ============================================================================
// D3-14: DRY repetition sampler, penalty_last_n, text-keyed logit_bias,
// --force-sampling, model-card default sampling profiles, & 3-tier EOS
// ============================================================================

pub struct DrySamplerConfig {
pub mut:
	multiplier        f32
	base              f32 = 1.75
	allowed_length    int = 2
	penalty_last_n    int = 256
	sequence_breakers []int
}

fn is_dry_breaker(tok int, breakers []int) bool {
	for b in breakers {
		if b == tok {
			return true
		}
	}
	return false
}

// Apply DRY (Don't Repeat Yourself) repetition penalty to `logits` in-place.
// Scans the last `cfg.penalty_last_n` tokens (`-1` = full history, `0` = off),
// finds every occurrence of the current suffix not crossing a sequence breaker,
// and penalizes each candidate continuation token `t` by:
//   multiplier * base^(max_match_len - allowed_length)
// when `max_match_len >= allowed_length`.
// Returns the number of distinct tokens penalized.
pub fn apply_dry_penalty(mut logits []f32, history []int, cfg DrySamplerConfig) int {
	if cfg.multiplier <= 0.0 || cfg.penalty_last_n == 0 || history.len < 2 || logits.len == 0 {
		return 0
	}
	allowed := if cfg.allowed_length > 0 { cfg.allowed_length } else { 1 }
	base := if cfg.base >= 1.0 { f64(cfg.base) } else { 1.0 }
	win_start := if cfg.penalty_last_n < 0 || cfg.penalty_last_n >= history.len {
		0
	} else {
		history.len - cfg.penalty_last_n
	}
	last_idx := history.len - 1
	last_tok := history[last_idx]
	if is_dry_breaker(last_tok, cfg.sequence_breakers) {
		return 0
	}
	// Map candidate next token -> maximum matched suffix length.
	mut max_match := map[int]int{}
	for pos := last_idx - 1; pos >= win_start; pos-- {
		if history[pos] != last_tok {
			continue
		}
		next_tok := history[pos + 1]
		if next_tok < 0 || next_tok >= logits.len || is_dry_breaker(next_tok, cfg.sequence_breakers) {
			continue
		}
		// Extend match backwards while tokens agree and neither is a sequence breaker.
		mut match_len := 1
		for {
			p_prev := pos - match_len
			e_prev := last_idx - match_len
			if p_prev < win_start || e_prev < win_start {
				break
			}
			if history[p_prev] != history[e_prev] {
				break
			}
			if is_dry_breaker(history[p_prev], cfg.sequence_breakers) {
				break
			}
			match_len++
		}
		if match_len >= allowed {
			prev_best := max_match[next_tok] or { 0 }
			if match_len > prev_best {
				max_match[next_tok] = match_len
			}
		}
	}
	mut penalized := 0
	for tid, mlen in max_match {
		exponent := f64(mlen - allowed)
		pen := f64(cfg.multiplier) * math.pow(base, exponent)
		logits[tid] = f32(f64(logits[tid]) - pen)
		penalized++
	}
	return penalized
}

// Apply repetition, frequency, and presence penalties strictly over the last
// `penalty_last_n` tokens (`0` = disabled, `-1` = full history).
// Returns the number of distinct tokens penalized.
pub fn apply_windowed_penalties(mut logits []f32, history []int, penalty_last_n int, rep_penalty f32, freq_penalty f32, pres_penalty f32) int {
	if penalty_last_n == 0 || history.len == 0 || logits.len == 0 {
		return 0
	}
	has_rep := rep_penalty > 0.0 && rep_penalty != 1.0
	has_freq := freq_penalty != 0.0
	has_pres := pres_penalty != 0.0
	if !has_rep && !has_freq && !has_pres {
		return 0
	}
	win_start := if penalty_last_n < 0 || penalty_last_n >= history.len {
		0
	} else {
		history.len - penalty_last_n
	}
	mut counts := map[int]int{}
	for i := win_start; i < history.len; i++ {
		tid := history[i]
		if tid >= 0 && tid < logits.len {
			counts[tid] = (counts[tid] or { 0 }) + 1
		}
	}
	mut touched := 0
	for tid, cnt in counts {
		mut v := logits[tid]
		if has_rep {
			if v > 0.0 {
				v /= rep_penalty
			} else {
				v *= rep_penalty
			}
		}
		if has_freq {
			v -= freq_penalty * f32(cnt)
		}
		if has_pres && cnt > 0 {
			v -= pres_penalty
		}
		logits[tid] = v
		touched++
	}
	return touched
}

pub struct ResolvedLogitBias {
pub:
	token_id int
	bias     f32
}

// Resolve `logit_bias` entries keyed either by integer token ID ("151645") or
// by literal token text ("<|im_end|>", "Sorry") against `vocab_strs`.
// Clamps biases to `[-max_abs_bias, +max_abs_bias]` and merges duplicate IDs.
pub fn resolve_text_logit_bias(raw_bias map[string]f32, vocab_strs []string, max_abs_bias f32) []ResolvedLogitBias {
	cap_bias := if max_abs_bias > 0.0 { max_abs_bias } else { f32(100.0) }
	mut merged := map[int]f32{}
	mut text_to_id := map[string]int{}
	for tid, s in vocab_strs {
		if s !in text_to_id {
			text_to_id[s] = tid
		}
	}
	for k, raw_v in raw_bias {
		mut v := raw_v
		if math.is_nan(f64(v)) {
			continue
		}
		if v > cap_bias {
			v = cap_bias
		} else if v < -cap_bias {
			v = -cap_bias
		}
		// Try integer token ID first when the entire key is ASCII digits.
		mut is_uint := k.len > 0
		for i := 0; i < k.len; i++ {
			if k[i] < `0` || k[i] > `9` {
				is_uint = false
				break
			}
		}
		if is_uint {
			tid := k.int()
			if tid >= 0 && tid < vocab_strs.len {
				merged[tid] = v
				continue
			}
		}
		// Exact text match in vocabulary.
		if tid := text_to_id[k] {
			merged[tid] = v
			continue
		}
		// Greedy longest-token decomposition for multi-token text bias strings.
		mut pos := 0
		for pos < k.len {
			rem := k[pos..]
			mut best_id := -1
			mut best_len := 0
			for tid, tok in vocab_strs {
				if tok.len > best_len && tok.len <= rem.len && rem.starts_with(tok) {
					best_len = tok.len
					best_id = tid
				}
			}
			if best_id < 0 {
				break
			}
			merged[best_id] = v
			pos += best_len
		}
	}
	mut ids := merged.keys()
	ids.sort()
	mut out := []ResolvedLogitBias{cap: ids.len}
	for tid in ids {
		out << ResolvedLogitBias{
			token_id: tid
			bias:     merged[tid]
		}
	}
	return out
}

pub fn apply_resolved_logit_bias(mut logits []f32, biases []ResolvedLogitBias) {
	for b in biases {
		if b.token_id >= 0 && b.token_id < logits.len {
			logits[b.token_id] += b.bias
		}
	}
}

pub struct ModelCardSamplingProfile {
pub:
	family         string
	params         SamplerParams
	dry            DrySamplerConfig
	penalty_last_n int = 64
}

// Model-card default sampling profiles keyed by checkpoint family name.
pub fn model_card_default_sampling(model_name string) ModelCardSamplingProfile {
	low := model_name.to_lower()
	if low.contains('qwen4') || low.contains('qwen3') || low.contains('qwen') {
		return ModelCardSamplingProfile{
			family:         'qwen'
			params:         SamplerParams{
				temperature:        0.6
				top_p:              0.95
				top_k:              20
				min_p:              0.0
				repetition_penalty: 1.0
				presence_penalty:   0.0
				frequency_penalty:  0.0
				max_tokens:         4096
			}
			dry:            DrySamplerConfig{
				multiplier:     0.0
				base:           1.75
				allowed_length: 2
				penalty_last_n: 256
			}
			penalty_last_n: 64
		}
	}
	if low.contains('deepseek') || low.contains('dsv4') {
		return ModelCardSamplingProfile{
			family:         'deepseek'
			params:         SamplerParams{
				temperature:        0.6
				top_p:              0.95
				top_k:              0
				min_p:              0.0
				repetition_penalty: 1.0
				max_tokens:         4096
			}
			dry:            DrySamplerConfig{
				multiplier:     0.0
				base:           1.75
				allowed_length: 2
				penalty_last_n: 256
			}
			penalty_last_n: 64
		}
	}
	if low.contains('gemma') {
		return ModelCardSamplingProfile{
			family:         'gemma'
			params:         SamplerParams{
				temperature:        1.0
				top_p:              0.95
				top_k:              64
				min_p:              0.0
				repetition_penalty: 1.0
				max_tokens:         4096
			}
			dry:            DrySamplerConfig{
				multiplier:     0.0
				base:           1.75
				allowed_length: 2
				penalty_last_n: 256
			}
			penalty_last_n: 64
		}
	}
	if low.contains('mistral') {
		return ModelCardSamplingProfile{
			family:         'mistral'
			params:         SamplerParams{
				temperature:        0.7
				top_p:              0.9
				top_k:              0
				min_p:              0.05
				repetition_penalty: 1.0
				max_tokens:         4096
			}
			dry:            DrySamplerConfig{
				multiplier:     0.0
				base:           1.75
				allowed_length: 2
				penalty_last_n: 256
			}
			penalty_last_n: 64
		}
	}
	return ModelCardSamplingProfile{
		family:         'default'
		params:         SamplerParams{}
		dry:            DrySamplerConfig{
			multiplier:     0.0
			base:           1.75
			allowed_length: 2
			penalty_last_n: 256
		}
		penalty_last_n: 64
	}
}

// Resolve effective sampling parameters:
//   - If `--force-sampling` (`force_sampling == true`), server-forced parameters
//     unconditionally override client request values.
//   - Otherwise, starts from the model-card default profile and overrides only
//     fields explicitly supplied in the request.
pub fn resolve_effective_sampling(req SamplerParams, req_has_temp bool, req_has_top_p bool, req_has_top_k bool, req_has_min_p bool, model_name string, force_sampling bool, forced SamplerParams) SamplerParams {
	if force_sampling {
		return normalize_sampler_params(forced)
	}
	prof := model_card_default_sampling(model_name)
	mut out := prof.params
	if req_has_temp {
		out.temperature = req.temperature
	}
	if req_has_top_p {
		out.top_p = req.top_p
	}
	if req_has_top_k {
		out.top_k = req.top_k
	}
	if req_has_min_p {
		out.min_p = req.min_p
	}
	out.repetition_penalty = req.repetition_penalty
	out.presence_penalty = req.presence_penalty
	out.frequency_penalty = req.frequency_penalty
	out.seed = req.seed
	if req.max_tokens > 0 {
		out.max_tokens = req.max_tokens
	}
	out.stop = req.stop.clone()
	return normalize_sampler_params(out)
}

pub struct EosResolutionResult {
pub:
	eos_ids []int
	tier    int
	source  string
}

fn dedup_valid_eos(raw []int, vocab_size int) []int {
	mut seen := map[int]bool{}
	mut out := []int{}
	for id in raw {
		if id >= 0 && (vocab_size <= 0 || id < vocab_size) && id !in seen {
			seen[id] = true
			out << id
		}
	}
	return out
}

// 3-tier resilient EOS resolution:
//   Tier 1: `generation_config.json` `eos_token_id`
//   Tier 2: `config.json` `eos_token_id`
//   Tier 3: Vocabulary probe for canonical end-of-turn / EOS sentinel strings
pub fn resolve_eos_tokens_3tier(gen_config_eos []int, config_eos []int, vocab_strs []string, vocab_size int) EosResolutionResult {
	eff_v := if vocab_size > 0 { vocab_size } else { vocab_strs.len }
	t1 := dedup_valid_eos(gen_config_eos, eff_v)
	if t1.len > 0 {
		return EosResolutionResult{
			eos_ids: t1
			tier:    1
			source:  'generation_config'
		}
	}
	t2 := dedup_valid_eos(config_eos, eff_v)
	if t2.len > 0 {
		return EosResolutionResult{
			eos_ids: t2
			tier:    2
			source:  'config'
		}
	}
	sentinels := [
		'<|im_end|>',
		'<|endoftext|>',
		'</s>',
		'<|eot_id|>',
		'<end_of_turn>',
		'<eos>',
		'<|end|>',
	]
	mut found := []int{}
	mut seen := map[int]bool{}
	for s in sentinels {
		for tid, tok in vocab_strs {
			if tok == s && tid !in seen {
				seen[tid] = true
				found << tid
			}
		}
	}
	if found.len > 0 {
		return EosResolutionResult{
			eos_ids: found
			tier:    3
			source:  'vocab_sentinel_probe'
		}
	}
	return EosResolutionResult{
		eos_ids: []int{}
		tier:    0
		source:  'none'
	}
}

// ============================================================================
// Head-packed parallel-KV multi-pass decode planner
// ============================================================================

// HeadPackedLoopPlan packs P recurrent passes across virtual head groups
// [1, L_max, P * H_kv, head_dim] so all P passes execute in a single parallel
// attention wave and read model weights once per decode step.
pub struct HeadPackedLoopPlan {
pub:
	num_passes           int
	num_q_heads          int
	num_kv_heads         int
	head_dim             int
	max_seq_len          int
	packed_q_heads       int
	packed_kv_heads      int
	pass_head_stride     int
	kv_head_elem_stride  int
	kv_token_elem_stride int
	kv_pass_elem_offset  []int
	weight_read_factor   f64
	kv_wave_count        int
}

pub fn plan_head_packed_loop_decode(num_passes int, num_q_heads int, num_kv_heads int, head_dim int, max_seq_len int) !HeadPackedLoopPlan {
	if num_passes < 1 {
		return error('plan_head_packed_loop_decode requires num_passes >= 1, got ${num_passes}')
	}
	if num_kv_heads < 1 || num_q_heads < num_kv_heads || num_q_heads % num_kv_heads != 0 {
		return error('invalid head geometry: num_q_heads=${num_q_heads} num_kv_heads=${num_kv_heads}')
	}
	if head_dim <= 0 || max_seq_len <= 0 {
		return error('head_dim (${head_dim}) and max_seq_len (${max_seq_len}) must be positive')
	}
	packed_kv := num_passes * num_kv_heads
	packed_q := num_passes * num_q_heads
	pass_elem_stride := num_kv_heads * head_dim
	mut pass_offsets := []int{cap: num_passes}
	for p := 0; p < num_passes; p++ {
		pass_offsets << p * pass_elem_stride
	}
	return HeadPackedLoopPlan{
		num_passes:           num_passes
		num_q_heads:          num_q_heads
		num_kv_heads:         num_kv_heads
		head_dim:             head_dim
		max_seq_len:          max_seq_len
		packed_q_heads:       packed_q
		packed_kv_heads:      packed_kv
		pass_head_stride:     num_kv_heads
		kv_head_elem_stride:  head_dim
		kv_token_elem_stride: packed_kv * head_dim
		kv_pass_elem_offset:  pass_offsets
		weight_read_factor:   f64(num_passes)
		kv_wave_count:        1
	}
}

pub fn (p &HeadPackedLoopPlan) packed_kv_head_index(pass_idx int, kv_head_idx int) !int {
	if pass_idx < 0 || pass_idx >= p.num_passes {
		return error('pass_idx ${pass_idx} out of range [0, ${p.num_passes})')
	}
	if kv_head_idx < 0 || kv_head_idx >= p.num_kv_heads {
		return error('kv_head_idx ${kv_head_idx} out of range [0, ${p.num_kv_heads})')
	}
	return pass_idx * p.pass_head_stride + kv_head_idx
}

pub fn (p &HeadPackedLoopPlan) packed_kv_element_offset(seq_pos int, pass_idx int, kv_head_idx int) !int {
	if seq_pos < 0 || seq_pos >= p.max_seq_len {
		return error('seq_pos ${seq_pos} out of range [0, ${p.max_seq_len})')
	}
	if pass_idx < 0 || pass_idx >= p.num_passes {
		return error('pass_idx ${pass_idx} out of range [0, ${p.num_passes})')
	}
	if kv_head_idx < 0 || kv_head_idx >= p.num_kv_heads {
		return error('kv_head_idx ${kv_head_idx} out of range [0, ${p.num_kv_heads})')
	}
	if pass_idx >= p.kv_pass_elem_offset.len {
		return error('kv_pass_elem_offset missing entry for pass ${pass_idx}')
	}
	return seq_pos * p.kv_token_elem_stride + p.kv_pass_elem_offset[pass_idx] + kv_head_idx * p.kv_head_elem_stride
}

// validate_head_packed_plan verifies injectivity/non-overlap across all (pass, head)
// pairs and confirms single-wave packing and exact bandwidth reduction invariants.
pub fn (p &HeadPackedLoopPlan) validate_head_packed_plan() ! {
	if p.num_passes < 1 || p.num_kv_heads < 1 || p.head_dim <= 0 || p.max_seq_len <= 0 {
		return error('invalid HeadPackedLoopPlan dimensions')
	}
	if p.packed_kv_heads != p.num_passes * p.num_kv_heads {
		return error('packed_kv_heads mismatch: ${p.packed_kv_heads} != ${p.num_passes * p.num_kv_heads}')
	}
	if p.kv_pass_elem_offset.len != p.num_passes {
		return error('kv_pass_elem_offset len ${p.kv_pass_elem_offset.len} != num_passes ${p.num_passes}')
	}
	if p.kv_wave_count != 1 {
		return error('expected single parallel attention wave, got ${p.kv_wave_count}')
	}
	if p.kv_token_elem_stride < p.packed_kv_heads * p.head_dim {
		return error('kv_token_elem_stride ${p.kv_token_elem_stride} smaller than packed token footprint')
	}
	// Check head-index injectivity and non-overlapping element intervals at seq_pos=0.
	mut seen_heads := map[int]bool{}
	mut intervals := [][]int{cap: p.num_passes * p.num_kv_heads}
	for pass_i := 0; pass_i < p.num_passes; pass_i++ {
		for h := 0; h < p.num_kv_heads; h++ {
			vhead := p.packed_kv_head_index(pass_i, h)!
			if vhead < 0 || vhead >= p.packed_kv_heads {
				return error('virtual head ${vhead} out of range [0, ${p.packed_kv_heads})')
			}
			if vhead in seen_heads {
				return error('virtual head collision at head ${vhead} for (pass=${pass_i}, kv_head=${h})')
			}
			seen_heads[vhead] = true
			start := p.packed_kv_element_offset(0, pass_i, h)!
			end := start + p.head_dim
			if start < 0 || end > p.kv_token_elem_stride {
				return error('element slice [${start}, ${end}) out of token stride [0, ${p.kv_token_elem_stride})')
			}
			for prev in intervals {
				if start < prev[1] && prev[0] < end {
					return error('overlapping KV element slices [${start}, ${end}) and [${prev[0]}, ${prev[1]})')
				}
			}
			intervals << [start, end]
		}
	}
}

// bandwidth_savings_summary computes (sequential_bytes, packed_bytes, reduction_factor)
// for a single decode step across num_passes.
pub fn (p &HeadPackedLoopPlan) bandwidth_savings_summary(model_weight_bytes u64) (u64, u64, f64) {
	if model_weight_bytes == 0 || p.num_passes <= 0 {
		return u64(0), u64(0), f64(0.0)
	}
	seq_bytes := model_weight_bytes * u64(p.num_passes)
	packed_bytes := model_weight_bytes
	factor := f64(seq_bytes) / f64(packed_bytes)
	return seq_bytes, packed_bytes, factor
}
