module cognition

// TriggerGrammarMode specifies whether grammar constraints apply from token 0
// or only after a multi-token trigger sequence (such as a closing reasoning tag).
pub enum TriggerGrammarMode {
	always
	triggered
}

// TriggerGrammarFsm tracks KMP prefix-match history across accepted tokens so
// speculative rollbacks straddling the trigger boundary compute the exact
// number of tokens to unwind from the downstream grammar matcher.
pub struct TriggerGrammarFsm {
pub:
	mode             TriggerGrammarMode
	trigger_sequence []int
pub mut:
	match_history      []int
	accepted_tokens    int
	grammar_tokens_fed int
}

// new_trigger_grammar_always creates an unconditionally engaged grammar controller.
pub fn new_trigger_grammar_always() TriggerGrammarFsm {
	return TriggerGrammarFsm{
		mode:             .always
		trigger_sequence: []int{}
		match_history:    []int{}
	}
}

// new_trigger_grammar_fsm creates a trigger-engaged grammar automaton that
// engages only after observing trigger_sequence in full.
pub fn new_trigger_grammar_fsm(trigger_sequence []int) !TriggerGrammarFsm {
	if trigger_sequence.len == 0 {
		return error('trigger_sequence must be non-empty')
	}
	return TriggerGrammarFsm{
		mode:             .triggered
		trigger_sequence: trigger_sequence.clone()
		match_history:    [0]
	}
}

// trigger_kmp_advance computes the next longest-prefix-suffix match length in
// [0, trigger_sequence.len], latching at trigger_sequence.len once engaged.
pub fn trigger_kmp_advance(trigger_sequence []int, matched int, token int) int {
	n := trigger_sequence.len
	if n == 0 {
		return 0
	}
	if matched >= n {
		return n
	}
	max_len := if matched + 1 <= n { matched + 1 } else { n }
	for l := max_len; l >= 1; l-- {
		if trigger_sequence[l - 1] != token {
			continue
		}
		mut prefix_ok := true
		for k in 0 .. (l - 1) {
			if trigger_sequence[matched + 1 - l + k] != trigger_sequence[k] {
				prefix_ok = false
				break
			}
		}
		if prefix_ok {
			return l
		}
	}
	return 0
}

// is_engaged reports whether the downstream grammar constraint is currently active.
pub fn (f &TriggerGrammarFsm) is_engaged() bool {
	if f.mode == .always {
		return true
	}
	return f.match_history.len > 0 && f.match_history[f.match_history.len - 1] == f.trigger_sequence.len
}

// current_match_len returns the current KMP prefix match length (0 for always mode).
pub fn (f &TriggerGrammarFsm) current_match_len() int {
	if f.mode == .always || f.match_history.len == 0 {
		return 0
	}
	return f.match_history[f.match_history.len - 1]
}

// accept_token advances the automaton by one token and returns true iff the
// grammar was already engaged before this token (meaning this token must be fed
// to the underlying grammar matcher).
pub fn (mut f TriggerGrammarFsm) accept_token(token int) bool {
	if f.mode == .always {
		f.accepted_tokens++
		f.grammar_tokens_fed++
		return true
	}
	prev_matched := f.match_history[f.match_history.len - 1]
	was_engaged := prev_matched == f.trigger_sequence.len
	next_matched := trigger_kmp_advance(f.trigger_sequence, prev_matched, token)
	f.match_history << next_matched
	f.accepted_tokens++
	if was_engaged {
		f.grammar_tokens_fed++
	}
	return was_engaged
}

// accept_batch advances the automaton across tokens in order and returns how
// many of those tokens were fed into the downstream grammar matcher.
pub fn (mut f TriggerGrammarFsm) accept_batch(tokens []int) int {
	mut fed := 0
	for tok in tokens {
		if f.accept_token(tok) {
			fed++
		}
	}
	return fed
}

// rollback unwinds num_tokens from match_history and returns the exact count of
// tokens that were fed to the downstream grammar matcher and must be rolled back.
pub fn (mut f TriggerGrammarFsm) rollback(num_tokens int) !int {
	if num_tokens < 0 || num_tokens > f.accepted_tokens {
		return error('invalid rollback count ${num_tokens} for ${f.accepted_tokens} accepted tokens')
	}
	if f.mode == .always {
		f.accepted_tokens -= num_tokens
		f.grammar_tokens_fed -= num_tokens
		return num_tokens
	}
	mut grammar_rollbacks := 0
	for _ in 0 .. num_tokens {
		_ = f.match_history.pop()
		prev_state := f.match_history[f.match_history.len - 1]
		if prev_state == f.trigger_sequence.len {
			grammar_rollbacks++
		}
	}
	f.accepted_tokens -= num_tokens
	f.grammar_tokens_fed -= grammar_rollbacks
	return grammar_rollbacks
}
