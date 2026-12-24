// Interleaved-baseline noise-spread-gated autotuner with atomic journal persistence.
module planner

import crypto.sha256
import json2
import math
import os
import time

#include <unistd.h>

fn C.fsync(fd int) int

pub struct AutotuneCandidate {
pub:
	knob_name string
	value     string
}

pub struct AutotuneSample {
pub:
	kind      string
	knob_name string
	value     string
	metric    f64
}

pub struct AutotuneDecision {
pub:
	knob_name    string
	value        string
	accepted     bool
	confirmed    bool
	gain         f64
	baseline_ref f64
	cand_metric  f64
	spread       f64
	margin       f64
	reason       string
}

pub struct AutotuneJournal {
pub mut:
	version              int = 1
	fingerprint          string
	content_tag          string
	hw_arch              string
	higher_is_better     bool
	margin               f64
	interleave_every     int = 2
	confirm_pairs        int = 2
	baseline_samples     []f64
	accepted_knobs       map[string]string
	completed_candidates []string
	decisions            []AutotuneDecision
	samples              []AutotuneSample
}

pub struct SpreadAutotunerConfig {
pub:
	margin           f64 = 0.05
	interleave_every int = 2
	confirm_pairs    int = 2
	higher_is_better bool
	journal_path     string
	content_tag      string
}

pub type MeasureFn = fn (active_knobs map[string]string) !f64

pub struct SpreadGatedAutotuner {
pub mut:
	hw      HardwareSpec
	cfg     SpreadAutotunerConfig
	journal AutotuneJournal
}

pub fn hardware_spec_fingerprint(hw HardwareSpec, content_tag string) string {
	canonical := 'v1|arch=${hw.arch}|dev=${hw.device_name}|cc=${hw.cc_major}.${hw.cc_minor}|sms=${hw.sms}|smem=${hw.smem_per_sm_bytes}|optin=${hw.optin_smem_per_block_bytes}|regs=${hw.regs_per_sm}|thr=${hw.max_threads_per_sm}|warp=${hw.warp_size}|l2=${hw.l2_bytes}|smclk=${hw.sm_clock_khz}|memclk=${hw.mem_clock_khz}|bus=${hw.mem_bus_width_bits}|bw=${hw.mem_bw_gbs:.3f}|content=${content_tag}'
	return sha256.hexhash(canonical)
}

fn validate_finite_metric(val f64, label string) !f64 {
	if math.is_nan(val) || math.is_inf(val, 0) {
		return error('non-finite metric for ${label}: ${val}')
	}
	return val
}

fn compute_autotune_gain(base_ref f64, cand f64, higher_is_better bool) f64 {
	if higher_is_better {
		return cand - base_ref
	}
	return base_ref - cand
}

fn median_f64(vals []f64) f64 {
	if vals.len == 0 {
		return 0.0
	}
	mut s := vals.clone()
	s.sort()
	mid := s.len / 2
	if s.len % 2 == 1 {
		return s[mid]
	}
	return 0.5 * (s[mid - 1] + s[mid])
}

fn save_autotune_journal_atomic(path string, j AutotuneJournal) ! {
	dir := os.dir(path)
	if dir.len > 0 && dir != '.' && !os.is_dir(dir) {
		os.mkdir_all(dir)!
	}
	payload := json2.encode(j, prettify: true) + '\n'
	tmp_path := '${path}.tmp.${os.getpid()}.${time.now().unix_nano()}'
	mut f := os.create(tmp_path)!
	f.write_string(payload) or {
		f.close()
		os.rm(tmp_path) or {}
		return err
	}
	f.flush()
	if C.fsync(f.fd) != 0 {
		f.close()
		os.rm(tmp_path) or {}
		return error('fsync failed for autotune journal tmp file: ${tmp_path}')
	}
	f.close()
	os.mv(tmp_path, path) or {
		os.rm(tmp_path) or {}
		return err
	}
}

fn load_autotune_journal(path string) !AutotuneJournal {
	txt := os.read_file(path)!
	j := json2.decode[AutotuneJournal](txt)!
	if j.version != 1 {
		return error('unsupported autotune journal version ${j.version} in ${path}')
	}
	if j.fingerprint.len != 64 {
		return error('invalid autotune journal fingerprint in ${path}')
	}
	return j
}

pub fn new_spread_gated_autotuner(hw HardwareSpec, cfg SpreadAutotunerConfig) !SpreadGatedAutotuner {
	if math.is_nan(cfg.margin) || math.is_inf(cfg.margin, 0) || cfg.margin < 0.0 {
		return error('invalid autotuner margin: ${cfg.margin}')
	}
	interleave := if cfg.interleave_every > 0 { cfg.interleave_every } else { 2 }
	confirm_pairs := if cfg.confirm_pairs > 0 { cfg.confirm_pairs } else { 2 }
	fp := hardware_spec_fingerprint(hw, cfg.content_tag)
	resolved_cfg := SpreadAutotunerConfig{
		margin:           cfg.margin
		interleave_every: interleave
		confirm_pairs:    confirm_pairs
		higher_is_better: cfg.higher_is_better
		journal_path:     cfg.journal_path
		content_tag:      cfg.content_tag
	}
	mut journal := AutotuneJournal{
		version:          1
		fingerprint:      fp
		content_tag:      cfg.content_tag
		hw_arch:          hw.arch
		higher_is_better: cfg.higher_is_better
		margin:           cfg.margin
		interleave_every: interleave
		confirm_pairs:    confirm_pairs
		accepted_knobs:   map[string]string{}
	}
	if cfg.journal_path.len > 0 && os.is_file(cfg.journal_path) {
		loaded := load_autotune_journal(cfg.journal_path)!
		if loaded.fingerprint != fp {
			return error('autotune journal fingerprint mismatch: journal=${loaded.fingerprint} current=${fp}')
		}
		if loaded.higher_is_better != cfg.higher_is_better {
			return error('autotune journal direction mismatch: journal=${loaded.higher_is_better} current=${cfg.higher_is_better}')
		}
		journal = loaded
	}
	return SpreadGatedAutotuner{
		hw:      hw
		cfg:     resolved_cfg
		journal: journal
	}
}

pub fn (a &SpreadGatedAutotuner) baseline_spread() f64 {
	if a.journal.baseline_samples.len < 2 {
		return 0.0
	}
	mut lo := a.journal.baseline_samples[0]
	mut hi := lo
	for v in a.journal.baseline_samples[1..] {
		if v < lo {
			lo = v
		}
		if v > hi {
			hi = v
		}
	}
	return hi - lo
}

pub fn (a &SpreadGatedAutotuner) accepted_knobs() map[string]string {
	return a.journal.accepted_knobs.clone()
}

fn (mut a SpreadGatedAutotuner) persist_if_configured() ! {
	if a.cfg.journal_path.len > 0 {
		save_autotune_journal_atomic(a.cfg.journal_path, a.journal)!
	}
}

fn (mut a SpreadGatedAutotuner) record_baseline(measure MeasureFn) !f64 {
	raw := measure(a.journal.accepted_knobs)!
	val := validate_finite_metric(raw, 'baseline')!
	a.journal.baseline_samples << val
	a.journal.samples << AutotuneSample{
		kind:   'baseline'
		metric: val
	}
	return val
}

pub fn (mut a SpreadGatedAutotuner) run(candidates []AutotuneCandidate, measure MeasureFn) ![]AutotuneDecision {
	for cand in candidates {
		if cand.knob_name.trim_space().len == 0 {
			return error('autotune candidate knob_name must be non-empty')
		}
	}
	// Seed at least 2 baseline readings so live noise spread = max(base) - min(base) is populated.
	for a.journal.baseline_samples.len < 2 {
		a.record_baseline(measure)!
	}
	a.persist_if_configured()!

	mut variants_since_base := 0
	for cand in candidates {
		cand_key := '${cand.knob_name}=${cand.value}'
		if cand_key in a.journal.completed_candidates {
			continue
		}
		if variants_since_base >= a.journal.interleave_every {
			a.record_baseline(measure)!
			variants_since_base = 0
			a.persist_if_configured()!
		}
		mut trial_knobs := a.journal.accepted_knobs.clone()
		trial_knobs[cand.knob_name] = cand.value
		raw_cand := measure(trial_knobs)!
		cand_val := validate_finite_metric(raw_cand, cand_key)!
		a.journal.samples << AutotuneSample{
			kind:      'candidate'
			knob_name: cand.knob_name
			value:     cand.value
			metric:    cand_val
		}
		variants_since_base++

		base_ref := median_f64(a.journal.baseline_samples)
		spread := a.baseline_spread()
		gain := compute_autotune_gain(base_ref, cand_val, a.journal.higher_is_better)
		if !(gain > a.journal.margin && gain > 2.0 * spread) {
			a.journal.decisions << AutotuneDecision{
				knob_name:    cand.knob_name
				value:        cand.value
				accepted:     false
				confirmed:    false
				gain:         gain
				baseline_ref: base_ref
				cand_metric:  cand_val
				spread:       spread
				margin:       a.journal.margin
				reason:       'rejected_noise_spread_or_margin_gate'
			}
			a.journal.completed_candidates << cand_key
			a.persist_if_configured()!
			continue
		}

		// Alternating AB/BA confirmation pairs to cancel thermal/clock drift.
		mut confirm_bases := []f64{cap: a.journal.confirm_pairs}
		mut confirm_cands := []f64{cap: a.journal.confirm_pairs}
		mut all_pairs_positive := true
		for pair_idx := 0; pair_idx < a.journal.confirm_pairs; pair_idx++ {
			mut cb := 0.0
			mut cc := 0.0
			if pair_idx % 2 == 0 {
				cb = validate_finite_metric(measure(a.journal.accepted_knobs)!, 'confirm_base')!
				cc = validate_finite_metric(measure(trial_knobs)!, 'confirm_cand:${cand_key}')!
			} else {
				cc = validate_finite_metric(measure(trial_knobs)!, 'confirm_cand:${cand_key}')!
				cb = validate_finite_metric(measure(a.journal.accepted_knobs)!, 'confirm_base')!
			}
			a.journal.samples << AutotuneSample{
				kind:      'confirm_base'
				knob_name: cand.knob_name
				value:     cand.value
				metric:    cb
			}
			a.journal.samples << AutotuneSample{
				kind:      'confirm_cand'
				knob_name: cand.knob_name
				value:     cand.value
				metric:    cc
			}
			a.journal.baseline_samples << cb
			confirm_bases << cb
			confirm_cands << cc
			if compute_autotune_gain(cb, cc, a.journal.higher_is_better) <= 0.0 {
				all_pairs_positive = false
			}
		}

		confirm_base_ref := median_f64(confirm_bases)
		confirm_cand_ref := median_f64(confirm_cands)
		confirm_spread := a.baseline_spread()
		confirm_gain := compute_autotune_gain(confirm_base_ref, confirm_cand_ref, a.journal.higher_is_better)
		confirmed := all_pairs_positive && confirm_gain > a.journal.margin
			&& confirm_gain > 2.0 * confirm_spread

		if confirmed {
			a.journal.accepted_knobs[cand.knob_name] = cand.value
			a.journal.baseline_samples = confirm_cands.clone()
			variants_since_base = 0
			a.journal.decisions << AutotuneDecision{
				knob_name:    cand.knob_name
				value:        cand.value
				accepted:     true
				confirmed:    true
				gain:         confirm_gain
				baseline_ref: confirm_base_ref
				cand_metric:  confirm_cand_ref
				spread:       confirm_spread
				margin:       a.journal.margin
				reason:       'accepted_after_alternating_confirm'
			}
		} else {
			a.journal.decisions << AutotuneDecision{
				knob_name:    cand.knob_name
				value:        cand.value
				accepted:     false
				confirmed:    false
				gain:         confirm_gain
				baseline_ref: confirm_base_ref
				cand_metric:  confirm_cand_ref
				spread:       confirm_spread
				margin:       a.journal.margin
				reason:       'rejected_failed_alternating_confirm'
			}
		}
		a.journal.completed_candidates << cand_key
		a.persist_if_configured()!
	}
	return a.journal.decisions.clone()
}
