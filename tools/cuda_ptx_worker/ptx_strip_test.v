// Scope: Unit tests for PTX dead .global fixed-point reachability stripper (A2-B9).
// Targets: tools/cuda_ptx_worker/ptx_strip.v.
// Invariants: dead globals removed, directly and transitively referenced globals kept,
//   comment/string mentions ignored, malformed syntax fails closed.
module main

fn test_strip_unused_ptx_globals_reachability() {
	sample := '.version 8.5
.target sm_120a
.global .align 4 .u32 dead_tbl[4] = {1, 2, 3, 4};
.global .align 8 .u64 live_base[1] = {0x1000};
.global .align 8 .u64 live_ptr[1] = {live_base};
// dead_tbl mentioned only in comment
.visible .entry kernel_main() {
    ld.global.u64 %rd1, [live_ptr];
    ret;
}'
	out, stripped := strip_unused_ptx_globals(sample) or {
		assert false, 'unexpected error: ${err}'
		return
	}
	assert stripped == 1
	assert !out.contains('dead_tbl[4]')
	assert out.contains('live_base')
	assert out.contains('live_ptr')
	assert out.contains('.visible .entry kernel_main()')
}

fn test_strip_unused_ptx_globals_fail_closed() {
	bad_brace := '.visible .entry k() { ret;'
	if _, _ := strip_unused_ptx_globals(bad_brace) {
		assert false, 'expected unbalanced brace failure'
	}
	bad_global := '.global .align 4 .u32 unterm[2] = {1, 2}'
	if _, _ := strip_unused_ptx_globals(bad_global) {
		assert false, 'expected unterminated .global failure'
	}
}
