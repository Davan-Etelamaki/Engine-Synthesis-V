// Scope: Unit tests for zero-g_idx natural-group GPTQ perm, post-norm fold, and JSON CLI (A1-#49).
// Targets: tools/gptq_fold/main.v.
// Invariants: permutation stays strictly inside each natural group, exact inverse,
//   post-norm fold matches FP64 reference, file round-trip matches, invalid JSON/group fails closed.
module main

import x.json2
import math
import os

fn test_static_natural_group_perm_and_inverse() {
	norms := [f64(0.2), 1.8, 0.9, 1.8, 3.0, 0.1, 2.5, 2.5]
	plan := build_static_natural_group_perm(norms, 4) or {
		assert false, 'unexpected error: ${err}'
		return
	}
	assert plan.num_groups == 2
	assert plan.perm[..4] == [1, 3, 2, 0]
	assert plan.perm[4..8] == [4, 6, 7, 5]
	for i := 0; i < norms.len; i++ {
		assert plan.inv_perm[plan.perm[i]] == i
	}
	assert math.abs(plan.group_scales[0] - 1.8) < 1e-12
	assert math.abs(plan.group_scales[1] - 3.0) < 1e-12
}

fn test_fold_post_norm_and_file_roundtrip() {
	w := [f64(2.0), -3.0, 0.5, 4.0]
	g := [f64(1.5), 2.0, -4.0, 0.25]
	out := fold_post_norm_into_weights(w, g) or {
		assert false, 'unexpected error: ${err}'
		return
	}
	assert math.abs(out[0] - 3.0) < 1e-12
	assert math.abs(out[1] - (-6.0)) < 1e-12
	assert math.abs(out[2] - (-2.0)) < 1e-12
	assert math.abs(out[3] - 1.0) < 1e-12

	tmp_dir := os.join_path(os.temp_dir(), 'es_gptq_fold_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { assert false; return }
	defer {
		os.rmdir_all(tmp_dir) or {
			eprintln('[gptq_fold_test] WARN: rmdir ${tmp_dir} failed: ${err}')
		}
	}
	in_path := os.join_path(tmp_dir, 'in.json')
	out_path := os.join_path(tmp_dir, 'out.json')
	bad_path := os.join_path(tmp_dir, 'bad.json')
	os.write_file(in_path, '{"act_norms":[0.5,2.0,1.0,3.0],"weights":[2.0,-3.0,0.5,4.0],"gamma":[1.5,2.0,-4.0,0.25]}') or {
		assert false
		return
	}
	res := run_gptq_fold_file(in_path, out_path, 2) or {
		assert false, 'unexpected file error: ${err}'
		return
	}
	assert res.num_groups == 2
	assert res.perm == [1, 0, 3, 2]
	decoded := json2.decode[GptqFoldOutput](os.read_file(out_path) or { assert false; return }) or {
		assert false, 'output JSON decode failed: ${err}'
		return
	}
	assert decoded.folded_weights.len == 4
	assert math.abs(decoded.folded_weights[1] - (-6.0)) < 1e-12

	if _ := run_gptq_fold_file(in_path, out_path, 3) {
		assert false, 'expected bad group size rejection'
	}
	os.write_file(bad_path, '{not-json') or { assert false; return }
	if _ := run_gptq_fold_file(bad_path, out_path, 2) {
		assert false, 'expected invalid JSON rejection'
	}
}
