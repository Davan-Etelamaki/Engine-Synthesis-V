module scheduler

import math

// is_finite_f32 returns true when x is neither NaN nor positive/negative infinity.
fn is_finite_f32(x f32) bool {
	xd := f64(x)
	return !math.is_nan(xd) && !math.is_inf(xd, 0)
}

// SampleParams carries per-lane sampling configuration for heterogeneous batches
// so concurrent lanes can mix greedy, stochastic, top-k/top-p, seed, and penalty
// settings inside one batched forward step without forcing homogeneous fallback.
pub struct SampleParams {
pub:
	temperature  f32
	top_p        f32 = 1.0
	top_k        int
	min_p        f32
	rep_penalty  f32 = 1.0
	freq_penalty f32
	pres_penalty f32
	seed         u64
}

pub fn (p SampleParams) normalized() SampleParams {
	return SampleParams{
		temperature:  if is_finite_f32(p.temperature) && p.temperature > 0.0 {
			p.temperature
		} else {
			f32(0.0)
		}
		top_p:        if p.top_p > 0.0 && p.top_p <= 1.0 { p.top_p } else { f32(1.0) }
		top_k:        if p.top_k > 0 { p.top_k } else { 0 }
		min_p:        if p.min_p > 0.0 && p.min_p <= 1.0 { p.min_p } else { f32(0.0) }
		rep_penalty:  if is_finite_f32(p.rep_penalty) && p.rep_penalty > 0.0 {
			p.rep_penalty
		} else {
			f32(1.0)
		}
		freq_penalty: if is_finite_f32(p.freq_penalty) { p.freq_penalty } else { f32(0.0) }
		pres_penalty: if is_finite_f32(p.pres_penalty) { p.pres_penalty } else { f32(0.0) }
		seed:         p.seed
	}
}

pub fn (p SampleParams) is_greedy() bool {
	return p.temperature <= 0.0 || p.top_k == 1
}

pub fn (p SampleParams) eql_sampler(other SampleParams) bool {
	a := p.normalized()
	b := other.normalized()
	return a.temperature == b.temperature && a.top_p == b.top_p && a.top_k == b.top_k
		&& a.min_p == b.min_p && a.rep_penalty == b.rep_penalty
		&& a.freq_penalty == b.freq_penalty && a.pres_penalty == b.pres_penalty
		&& a.seed == b.seed
}

pub fn (j &Job) sample_params() SampleParams {
	return SampleParams{
		temperature:  j.temperature
		top_p:        j.top_p
		top_k:        j.top_k
		min_p:        j.min_p
		rep_penalty:  j.rep_penalty
		freq_penalty: j.freq_penalty
		pres_penalty: j.pres_penalty
		seed:         j.seed
	}.normalized()
}

pub fn (r &SubmitReq) sample_params() SampleParams {
	return SampleParams{
		temperature:  r.temperature
		top_p:        r.top_p
		top_k:        r.top_k
		min_p:        r.min_p
		rep_penalty:  r.rep_penalty
		freq_penalty: r.freq_penalty
		pres_penalty: r.pres_penalty
		seed:         r.seed
	}.normalized()
}

// build_batch_sample_params extracts one normalized SampleParams entry per lane
// in a batch of ForwardVerifyInput descriptors and reports whether the batch is
// heterogeneous across its lanes.
pub fn build_batch_sample_params(inputs []ForwardVerifyInput) ([]SampleParams, bool) {
	mut out := []SampleParams{cap: inputs.len}
	mut hetero := false
	for i, inp in inputs {
		sp := inp.sample_params.normalized()
		if i > 0 && !sp.eql_sampler(out[0]) {
			hetero = true
		}
		out << sp
	}
	return out, hetero
}

// resolve_lane_sample_params returns the per-lane SampleParams for row_idx,
// falling back to a normalized default when row_idx is out of range.
pub fn resolve_lane_sample_params(batch []SampleParams, row_idx int) SampleParams {
	if row_idx >= 0 && row_idx < batch.len {
		return batch[row_idx].normalized()
	}
	return SampleParams{}
}

// batch_sample_params_for_jobs gathers per-lane SampleParams for the requested
// active job IDs and reports whether their sampling descriptors differ.
pub fn (s &Scheduler) batch_sample_params_for_jobs(job_ids []int) ([]SampleParams, bool) {
	mut out := []SampleParams{cap: job_ids.len}
	mut hetero := false
	for jid in job_ids {
		idx := s.find_job_idx(jid)
		if idx < 0 {
			continue
		}
		sp := s.jobs[idx].sample_params()
		if out.len > 0 && !sp.eql_sampler(out[0]) {
			hetero = true
		}
		out << sp
	}
	return out, hetero
}
