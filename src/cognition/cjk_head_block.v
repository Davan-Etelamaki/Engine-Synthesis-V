module cognition

import os

// CJK / East-Asian token head-block (`HQ_HEAD_BLOCK`, D3-12):
// Precomputes a vocabulary bitmask and active LM-head row list that masks East-Asian
// script tokens (CJK Unified Ideographs, Extensions A-G, Compatibility, Radicals/Punct,
// Hiragana, Katakana, Bopomofo, Hangul) on non-CJK prompts to prevent stray CJK leakage
// and reduce LM-head screening rows.
pub struct CjkHeadBlockConfig {
pub:
	enabled                bool = true
	block_cjk              bool = true
	block_kana             bool = true
	block_hangul           bool = true
	block_fullwidth        bool
	allow_if_prompt_has_cjk bool = true
}

pub struct CjkHeadBlock {
pub:
	cfg           CjkHeadBlockConfig
	vocab_size    int
	allowed_mask  VocabBitmask
	blocked_ids   []int
	blocked_count int
}

pub fn cjk_head_block_enabled_from_env() bool {
	val := os.getenv('HQ_HEAD_BLOCK').trim_space().to_lower()
	return val == '1' || val == 'true' || val == 'yes' || val == 'on'
}

@[inline]
pub fn is_cjk_codepoint(cp u32, cfg CjkHeadBlockConfig) bool {
	if cfg.block_cjk {
		// CJK Radicals Supplement, Kangxi Radicals, Ideographic Description, CJK Symbols & Punctuation
		if cp >= 0x2E80 && cp <= 0x303F {
			return true
		}
		// Bopomofo, CJK Strokes, Enclosed CJK, CJK Compatibility
		if cp >= 0x3100 && cp <= 0x312F {
			return true
		}
		if cp >= 0x3190 && cp <= 0x33FF {
			return true
		}
		// CJK Unified Ideographs Extension A
		if cp >= 0x3400 && cp <= 0x4DBF {
			return true
		}
		// CJK Unified Ideographs (main block)
		if cp >= 0x4E00 && cp <= 0x9FFF {
			return true
		}
		// CJK Compatibility Ideographs
		if cp >= 0xF900 && cp <= 0xFAFF {
			return true
		}
		// CJK Extensions B..G (SIP/TIP)
		if cp >= 0x20000 && cp <= 0x323AF {
			return true
		}
	}
	if cfg.block_kana {
		// Hiragana & Katakana
		if (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) {
			return true
		}
	}
	if cfg.block_hangul {
		// Hangul Jamo, Compatibility Jamo, Syllables
		if (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F)
			|| (cp >= 0xAC00 && cp <= 0xD7AF) {
			return true
		}
	}
	if cfg.block_fullwidth {
		if cp >= 0xFF00 && cp <= 0xFFEF {
			return true
		}
	}
	return false
}

// Decode UTF-8 string into Unicode codepoints and report whether any codepoint
// belongs to the configured CJK/East-Asian ranges.
pub fn is_cjk_token(tok string, cfg CjkHeadBlockConfig) bool {
	mut i := 0
	for i < tok.len {
		b0 := tok[i]
		if b0 < 0x80 {
			i++
			continue
		}
		mut cp := u32(0)
		mut step := 1
		if (b0 & 0xE0) == 0xC0 && i + 1 < tok.len {
			cp = (u32(b0 & 0x1F) << 6) | u32(tok[i + 1] & 0x3F)
			step = 2
		} else if (b0 & 0xF0) == 0xE0 && i + 2 < tok.len {
			cp = (u32(b0 & 0x0F) << 12) | (u32(tok[i + 1] & 0x3F) << 6) | u32(tok[i + 2] & 0x3F)
			step = 3
		} else if (b0 & 0xF8) == 0xF0 && i + 3 < tok.len {
			cp = (u32(b0 & 0x07) << 18) | (u32(tok[i + 1] & 0x3F) << 12) | (u32(tok[i + 2] & 0x3F) << 6) | u32(tok[i + 3] & 0x3F)
			step = 4
		}
		if cp > 0 && is_cjk_codepoint(cp, cfg) {
			return true
		}
		i += step
	}
	return false
}

pub fn text_contains_cjk(text string) bool {
	return is_cjk_token(text, CjkHeadBlockConfig{})
}

pub fn build_cjk_head_block(vocab_strs []string, cfg CjkHeadBlockConfig) CjkHeadBlock {
	mut mask := new_vocab_bitmask(vocab_strs.len)
	mask.allow_all()
	mut blocked := []int{}
	if cfg.enabled {
		for id, tok in vocab_strs {
			if is_cjk_token(tok, cfg) {
				mask.clear_allowed(id)
				blocked << id
			}
		}
	}
	return CjkHeadBlock{
		cfg:           cfg
		vocab_size:    vocab_strs.len
		allowed_mask:  mask
		blocked_ids:   blocked
		blocked_count: blocked.len
	}
}

// Returns true when the head-block should be enforced for `prompt_text`.
// Automatically bypasses when `allow_if_prompt_has_cjk` is true and the prompt contains CJK.
pub fn (b &CjkHeadBlock) should_apply(prompt_text string) bool {
	if !b.cfg.enabled || b.blocked_count == 0 {
		return false
	}
	if b.cfg.allow_if_prompt_has_cjk && is_cjk_token(prompt_text, b.cfg) {
		return false
	}
	return true
}

// Intersect an existing VocabBitmask in-place with the CJK head-block mask (O(V/32)).
pub fn (b &CjkHeadBlock) apply_to_bitmask(mut mask VocabBitmask) {
	if !b.cfg.enabled {
		return
	}
	n := if mask.words.len < b.allowed_mask.words.len {
		mask.words.len
	} else {
		b.allowed_mask.words.len
	}
	for i := 0; i < n; i++ {
		mask.words[i] &= b.allowed_mask.words[i]
	}
}

// Mask blocked CJK token logits in-place to `-1e30` before sampling.
pub fn (b &CjkHeadBlock) apply_to_logits(mut logits []f32) {
	if !b.cfg.enabled {
		return
	}
	for id in b.blocked_ids {
		if id >= 0 && id < logits.len {
			logits[id] = f32(-1e30)
		}
	}
}

// apply_cjk_mask is a zero-allocation live entry point that enforces the CJK
// head-block on `logits` in-place when `prompt_text` does not request CJK.
// Returns true if the mask was applied, false if bypassed or disabled.
pub fn (b &CjkHeadBlock) apply_cjk_mask(mut logits []f32, prompt_text string) bool {
	if !b.should_apply(prompt_text) {
		return false
	}
	b.apply_to_logits(mut logits)
	return true
}

// apply_cjk_mask_raw applies the CJK head-block directly to a raw f32 logits
// buffer without heap allocations. Returns true if applied.
pub fn (b &CjkHeadBlock) apply_cjk_mask_raw(logits &f32, vocab_len int, prompt_text string) bool {
	if logits == unsafe { nil } || vocab_len <= 0 || !b.should_apply(prompt_text) {
		return false
	}
	for id in b.blocked_ids {
		if id >= 0 && id < vocab_len {
			unsafe {
				logits[id] = f32(-1e30)
			}
		}
	}
	return true
}

// Return the compacted list of active (non-blocked) vocabulary row indices for LM-head screening.
pub fn (b &CjkHeadBlock) active_row_indices() []int {
	mut rows := []int{cap: b.vocab_size - b.blocked_count}
	for id := 0; id < b.vocab_size; id++ {
		if b.allowed_mask.is_allowed(id) {
			rows << id
		}
	}
	return rows
}
