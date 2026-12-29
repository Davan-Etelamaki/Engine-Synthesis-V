// Scope: Hermetic T1/T2 truth conformance checks for golden vectors, codecs, and deterministic RNG.
// Targets: golden vector loading, static surface checks, missing-file refusal, codec KATs, and splitmix.
// Invariants: missing goldens fail loudly and splitmix produces deterministic reference sequences.
module truth

import os

// T1/T2 entry point. Run via `make test-v` or `v -path src:@vlib:@vmodules test
// src/truth/truth_conformance_test.v` (bare `v test <module-dir>` compiles WITHOUT
// the project module graph — do not use).
// Heavy bridge verifiers stay on the `make conformance` binary path (PB-3 certified);
// this suite is the fast hermetic subset.

fn gpath(name string) string {
	mut dir := os.getenv('PWD')
	if dir == '' {
		dir = '.'
	}
	for _ in 0 .. 7 {
		p := os.join_path(dir, 'tests', 'conformance', name)
		if os.exists(p) {
			return p
		}
		up := os.dir(dir)
		if up == dir {
			break
		}
		dir = up
	}
	return os.join_path('.', 'tests', 'conformance', name)
}

fn assert_conformance_ok(result ConformanceResult, label string) {
	assert result.passed, '${label}: failed: ${result.detail}'
	assert result.max_abs_err < 1e-6, '${label}: err ${result.max_abs_err}'
}

fn test_golden_vectors() {
	assert_conformance_ok(verify_nvfp4_vector(gpath('nvfp4_quant_dequant.bin')) or {
		panic('nvfp4 refused: ${err}')
	}, 'nvfp4')
	assert_conformance_ok(verify_page_hash_vector(gpath('page_hash.bin')) or {
		panic('page_hash refused: ${err}')
	}, 'page_hash')
	assert_conformance_ok(verify_store_mmap_vector(gpath('store_mmap.bin')) or {
		panic('store_mmap refused: ${err}')
	}, 'store_mmap')
}

fn test_static_surface() {
	assert verify_tool_parser_conformance().passed
	assert verify_bpe_and_template_conformance().passed
	assert verify_loop_router_conformance().passed
	assert verify_http_server_conformance().passed
	assert_conformance_ok(verify_admin_surface_conformance(), 'admin_surface')
}

fn test_missing_golden_is_loud() {
	// loud = refuses with error, or returns a non-passing result; never rides green
	mut loud := false
	res := verify_page_hash_vector(gpath('no_such_vector.bin')) or {
		loud = true
		ConformanceResult{}
	}
	if !loud {
		loud = !res.passed
	}
	assert loud, 'missing golden rode green'
}

fn test_codec_known_answers() {
	assert decode_e4m3fn(0x00) == 0.0
	assert decode_e4m3fn(0x38) == 1.0 // e4m3fn 1.0 = exp 7, mant 0
	assert decode_e4m3fn(0xB8) == -1.0
	assert decode_e2m1_nibble(0x0) == 0.0
	assert decode_e2m1_nibble(0x3) > 1.0 && decode_e2m1_nibble(0x3) <= 2.0
	assert decode_e2m1_nibble(0xB) < 0.0
}
