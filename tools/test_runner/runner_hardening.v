// Scope: Shared behavior-affecting environment-variable signature helper for
// es_test_runner compile cache keys (folds sorted ESV_*/CUDA_*/V_* vars while
// excluding ephemeral *_TIMINGS*, *_LOG*, *_TRACE*, *_KEY, *_SECRET, *_TOKEN,
// and *_URL entries).
module main

import crypto.sha256
import os
import strings

// collect_runner_behavior_env_sig folds sorted behavior-affecting ESV_*/CUDA_*/V_*
// environment variables (excluding ephemeral/secret keys) into a SHA-256 hex digest.
fn collect_runner_behavior_env_sig() string {
	env := os.environ()
	mut keys := []string{}
	for k, _ in env {
		is_cov_key := k in ['ES_COV_GCOV_LINK_ARG', 'ES_COV_LLD_FLAG', 'ES_COV_CCACHE_BIN']
		if !is_cov_key && !(k.starts_with('ESV_') || k.starts_with('CUDA_') || k.starts_with('V_')) {
			continue
		}
		if !is_cov_key && (k.contains('_TIMINGS') || k.contains('_LOG') || k.contains('_TRACE')
			|| k.ends_with('_KEY') || k.ends_with('_SECRET') || k.ends_with('_TOKEN')
			|| k.ends_with('_URL') || k.ends_with('_JOBS') || k.ends_with('_WAIT_SEC')
			|| k in ['ESV_NO_PASS_CACHE', 'ESV_V_BIN', 'ESV_DISABLE_NVML', 'CUDA_VISIBLE_DEVICES',
				'V_CACHE_DIR', 'ESV_FV_WORK_TMP', 'ESV_FV_LANE_PID', 'ESV_FV_MAX_TOTAL']) {
			continue
		}
		keys << k
	}
	keys.sort()
	mut sb := strings.new_builder(keys.len * 32)
	for k in keys {
		sb.writeln('${k}=${env[k]}')
	}
	return sha256.sum(sb.str().bytes()).hex()
}
