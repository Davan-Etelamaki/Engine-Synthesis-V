// Unit tests for CJK head-block injected flag state, parser defaults, and contracts block builder.
// Scope: src/cognition/policy/cjk_head_block.v without reading process environment.
// Invariants: default enabled state is false; parse_cjk_head_block_flag respects caller
//             default_enabled on empty input; English prompts apply block while CJK prompts bypass.
module policy

import contracts

fn test_cjk_head_block_injected_flag_and_parser() {
	prev := cjk_head_block_enabled()
	defer {
		set_cjk_head_block_enabled(prev)
	}
	set_cjk_head_block_enabled(false)
	assert !cjk_head_block_enabled()

	set_cjk_head_block_enabled(true)
	assert cjk_head_block_enabled()

	// Canonical parser honors explicit caller default on empty/whitespace input
	// (policy defaults false; dflash_drafter.v defaults true).
	assert !parse_cjk_head_block_flag('', false)
	assert !parse_cjk_head_block_flag('   ', false)
	assert parse_cjk_head_block_flag('', true)
	assert parse_cjk_head_block_flag('   ', true)

	for truthy in ['1', 'true', 'TRUE', 'yes', ' on '] {
		assert parse_cjk_head_block_flag(truthy, false)
	}
	for falsy in ['0', 'false', 'no', 'off', 'enabled'] {
		assert !parse_cjk_head_block_flag(falsy, true)
	}
}

fn test_cjk_head_block_contracts_builder_and_bypass() {
	vocab := ['hello', '世界', 'world', 'かな']
	blk := contracts.build_cjk_head_block(vocab, CjkHeadBlockConfig{
		enabled: true
	})
	assert blk.blocked_count == 2
	assert blk.blocked_ids == [1, 3]
	assert blk.should_apply('hello world')
	assert !blk.should_apply('translate 世界')

	blk_off := contracts.build_cjk_head_block(vocab, CjkHeadBlockConfig{
		enabled: false
	})
	assert blk_off.blocked_count == 0
	assert !blk_off.should_apply('hello world')
}
