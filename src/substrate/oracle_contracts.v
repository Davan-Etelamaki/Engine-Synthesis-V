module substrate

import math

// Cross-engine logit & chat-template parity oracles,
// contract-driven schema & adapter-isolation guards, quantization ablation & LoRA MMLU
// forgetting probes, BFCL/RULER/SWE-bench regrade harness, and Playwright UI contracts.

pub struct LogitParityReport {
pub:
	passed       bool
	max_abs_err  f64
	cosine_sim   f64
	kl_fwd       f64
	top1_match   bool
	ref_argmax   int
	cand_argmax  int
	reason       string
}

fn softmax_stable(logits []f64) []f64 {
	if logits.len == 0 {
		return []f64{}
	}
	mut mx := logits[0]
	for v in logits {
		if v > mx {
			mx = v
		}
	}
	mut exps := []f64{len: logits.len}
	mut sum := 0.0
	for i, v in logits {
		e := math.exp(v - mx)
		exps[i] = e
		sum += e
	}
	if sum <= 0.0 {
		return exps
	}
	for i := 0; i < exps.len; i++ {
		exps[i] /= sum
	}
	return exps
}

pub fn compare_cross_engine_logits(ref_logits []f64, cand_logits []f64, max_abs_tol f64, max_kl_tol f64) LogitParityReport {
	if ref_logits.len == 0 || ref_logits.len != cand_logits.len {
		return LogitParityReport{
			passed: false
			reason: 'dimension_mismatch'
		}
	}
	mut max_err := 0.0
	mut dot := 0.0
	mut nr := 0.0
	mut nc := 0.0
	mut ref_arg := 0
	mut cand_arg := 0
	for i := 0; i < ref_logits.len; i++ {
		r := ref_logits[i]
		c := cand_logits[i]
		if math.is_nan(r) || math.is_nan(c) || math.is_inf(r, 0) || math.is_inf(c, 0) {
			return LogitParityReport{
				passed: false
				reason: 'non_finite_logit'
			}
		}
		d := math.abs(r - c)
		if d > max_err {
			max_err = d
		}
		dot += r * c
		nr += r * r
		nc += c * c
		if r > ref_logits[ref_arg] {
			ref_arg = i
		}
		if c > cand_logits[cand_arg] {
			cand_arg = i
		}
	}
	cos := if nr > 0.0 && nc > 0.0 { dot / (math.sqrt(nr) * math.sqrt(nc)) } else { 0.0 }
	p := softmax_stable(ref_logits)
	q := softmax_stable(cand_logits)
	mut kl := 0.0
	for i := 0; i < p.len; i++ {
		if p[i] > 1e-15 {
			qi := math.max(q[i], 1e-15)
			kl += p[i] * math.log(p[i] / qi)
		}
	}
	top1 := ref_arg == cand_arg
	ok := top1 && max_err <= max_abs_tol && kl <= max_kl_tol
	reason := if ok {
		'ok'
	} else if !top1 {
		'top1_mismatch'
	} else if max_err > max_abs_tol {
		'max_abs_err_exceeded'
	} else {
		'kl_exceeded'
	}
	return LogitParityReport{
		passed:      ok
		max_abs_err: max_err
		cosine_sim:  cos
		kl_fwd:      kl
		top1_match:  top1
		ref_argmax:  ref_arg
		cand_argmax: cand_arg
		reason:      reason
	}
}

pub struct ChatTemplateParityResult {
pub:
	exact_match     bool
	first_diff_byte int
	ref_len         int
	cand_len        int
}

pub fn check_chat_template_parity(ref_rendered string, cand_rendered string) ChatTemplateParityResult {
	min_len := if ref_rendered.len < cand_rendered.len { ref_rendered.len } else { cand_rendered.len }
	for i := 0; i < min_len; i++ {
		if ref_rendered[i] != cand_rendered[i] {
			return ChatTemplateParityResult{
				exact_match:     false
				first_diff_byte: i
				ref_len:         ref_rendered.len
				cand_len:        cand_rendered.len
			}
		}
	}
	if ref_rendered.len != cand_rendered.len {
		return ChatTemplateParityResult{
			exact_match:     false
			first_diff_byte: min_len
			ref_len:         ref_rendered.len
			cand_len:        cand_rendered.len
		}
	}
	return ChatTemplateParityResult{
		exact_match:     true
		first_diff_byte: -1
		ref_len:         ref_rendered.len
		cand_len:        cand_rendered.len
	}
}

pub struct ContractSchemaSpec {
pub:
	route          string
	expected_code  int = 200
	required_keys  []string
	forbidden_keys []string // adapter-isolation / secret-leak guard
}

pub struct ContractVerdict {
pub:
	passed     bool
	missing    []string
	leaked     []string
	status_ok  bool
}

pub fn verify_api_contract(spec ContractSchemaSpec, status_code int, body_json string) ContractVerdict {
	status_ok := status_code == spec.expected_code
	mut missing := []string{}
	for k in spec.required_keys {
		if !body_json.contains('"${k}"') {
			missing << k
		}
	}
	mut leaked := []string{}
	for f in spec.forbidden_keys {
		if body_json.contains('"${f}"') {
			leaked << f
		}
	}
	return ContractVerdict{
		passed:    status_ok && missing.len == 0 && leaked.len == 0
		missing:   missing
		leaked:    leaked
		status_ok: status_ok
	}
}

pub fn check_quant_ablation_budget(baseline_ppl f64, quant_ppl f64, max_delta_pct f64) bool {
	if baseline_ppl <= 0.0 || quant_ppl <= 0.0 || max_delta_pct < 0.0 {
		return false
	}
	delta_pct := ((quant_ppl - baseline_ppl) / baseline_ppl) * 100.0
	return delta_pct <= max_delta_pct
}

pub fn check_lora_forgetting(base_mmlu_pct f64, lora_mmlu_pct f64, max_drop_pp f64) bool {
	if base_mmlu_pct < 0.0 || lora_mmlu_pct < 0.0 || max_drop_pp < 0.0 {
		return false
	}
	drop := base_mmlu_pct - lora_mmlu_pct
	return drop <= max_drop_pp
}

pub struct TaskRegradeItem {
pub:
	task_id      string
	suite        string // 'bfcl' | 'ruler' | 'swebench'
	baseline_ok  bool
	candidate_ok bool
}

pub struct RegradeReport {
pub:
	suite           string
	total           int
	baseline_pass   int
	candidate_pass  int
	regressions     int
	improvements    int
	pass_rate_pct   f64
	gate_passed     bool
}

pub fn evaluate_regrade_suite(suite string, items []TaskRegradeItem, max_regressions int) RegradeReport {
	mut base_p := 0
	mut cand_p := 0
	mut reg := 0
	mut imp := 0
	for it in items {
		if it.baseline_ok {
			base_p++
		}
		if it.candidate_ok {
			cand_p++
		}
		if it.baseline_ok && !it.candidate_ok {
			reg++
		}
		if !it.baseline_ok && it.candidate_ok {
			imp++
		}
	}
	tot := items.len
	rate := if tot > 0 { (f64(cand_p) / f64(tot)) * 100.0 } else { 0.0 }
	return RegradeReport{
		suite:          suite
		total:          tot
		baseline_pass:  base_p
		candidate_pass: cand_p
		regressions:    reg
		improvements:   imp
		pass_rate_pct:  rate
		gate_passed:    tot > 0 && reg <= max_regressions
	}
}

pub struct PlaywrightScenario {
pub:
	name               string
	route              string
	selectors          []string
	allow_external_net bool
}

pub struct UiTestManifestVerdict {
pub:
	valid      bool
	violations []string
}

pub fn validate_ui_test_manifest(scenarios []PlaywrightScenario) UiTestManifestVerdict {
	mut violations := []string{}
	if scenarios.len == 0 {
		violations << 'empty_scenarios'
	}
	for sc in scenarios {
		if sc.name.trim_space().len == 0 {
			violations << 'unnamed_scenario'
		}
		if !sc.route.starts_with('/') {
			violations << 'non_relative_route:${sc.route}'
		}
		if sc.selectors.len == 0 {
			violations << 'no_selectors:${sc.name}'
		}
		if sc.allow_external_net {
			violations << 'external_net_leak:${sc.name}'
		}
	}
	return UiTestManifestVerdict{
		valid:      violations.len == 0
		violations: violations
	}
}
