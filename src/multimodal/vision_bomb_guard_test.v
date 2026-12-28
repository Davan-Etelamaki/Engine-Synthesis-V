// Scope: Adversarial unit tests for multimodal PNG zlib bomb time, ratio, and byte guards.
// Targets: PngInflateBudget, png_inflate_budget_cb.
// Invariants: Expired per-MiB deadline, >100x expansion ratio above 1 MiB, and hard limit
//             overflows abort immediately.
module multimodal

import time

fn test_png_inflate_budget_cb_time_ratio_and_limit_guards() {
	mut ok_b := PngInflateBudget{
		limit:          4096
		compressed_len: 100
		max_ratio:      png_bomb_max_ratio
		deadline_ns:    i64(time.sys_mono_now()) + i64(time.second)
	}
	assert png_inflate_budget_cb('hello'.bytes(), voidptr(&ok_b)) == 5
	assert !ok_b.exceeded && !ok_b.ratio_exceeded && !ok_b.timeout_exceeded

	mut to_b := PngInflateBudget{
		limit:       4096
		deadline_ns: i64(time.sys_mono_now()) - 1
	}
	assert png_inflate_budget_cb('hello'.bytes(), voidptr(&to_b)) == 0
	assert to_b.timeout_exceeded

	mut ratio_b := PngInflateBudget{
		total:          1024 * 1024
		limit:          32 * 1024 * 1024
		compressed_len: 1024
		max_ratio:      png_bomb_max_ratio
		deadline_ns:    i64(time.sys_mono_now()) + i64(time.second)
	}
	assert png_inflate_budget_cb([u8(1)], voidptr(&ratio_b)) == 0
	assert ratio_b.ratio_exceeded

	mut lim_b := PngInflateBudget{
		total:       10
		limit:       12
		deadline_ns: i64(time.sys_mono_now()) + i64(time.second)
	}
	assert png_inflate_budget_cb('abc'.bytes(), voidptr(&lim_b)) == 0
	assert lim_b.exceeded
}
