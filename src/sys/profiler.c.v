module sys

import strings
import sync

pub struct ProfilerConfig {
pub:
	enable_nvtx bool
}

// Init-once startup-frozen cell (OBJ-GLOB-01 carve-out c).
// Call configure_profiler once during startup before traffic.
const g_profiler_cfg = sync.new_once_lock[ProfilerConfig]()

pub fn configure_profiler(cfg ProfilerConfig) {
	mut cell := unsafe { g_profiler_cfg }
	if !cell.set(cfg) {
		eprintln('[profiler] WARN: configure_profiler ignored; startup config already frozen')
	}
}

fn current_profiler_config() ProfilerConfig {
	return g_profiler_cfg.get() or { ProfilerConfig{} }
}

// Dynamic NVTX3 range markers, per-stage/component CUDA-event profiler
// (phase-timing / prefill component profiler), and
// longctx / tokenize telemetry accumulators.

type FnNvtxRangePushA = fn (&char) int
type FnNvtxRangePop = fn () int

pub struct NvtxTraceEvent {
pub:
	name   string
	depth  int
	is_pop bool
}

pub struct NvtxTracer {
pub mut:
	enabled      bool
	lib_loaded   bool
	active_depth int
	push_count   u64
	pop_count    u64
	underflows   u64
	events       []NvtxTraceEvent
mut:
	lib_handle voidptr
	fn_push    voidptr
	fn_pop     voidptr
}

pub fn new_nvtx_tracer_with_config(enable bool, cfg ProfilerConfig) NvtxTracer {
	mut t := NvtxTracer{
		enabled: enable || cfg.enable_nvtx
		events:  []NvtxTraceEvent{}
	}
	if t.enabled {
		handle := C.dlopen(c'libnvToolsExt.so.1', rtld_lazy | rtld_local)
		if handle != unsafe { nil } {
			p_push := C.dlsym(handle, c'nvtxRangePushA')
			p_pop := C.dlsym(handle, c'nvtxRangePop')
			if p_push != unsafe { nil } && p_pop != unsafe { nil } {
				t.lib_handle = handle
				t.fn_push = p_push
				t.fn_pop = p_pop
				t.lib_loaded = true
			} else {
				C.dlclose(handle)
			}
		}
	}
	return t
}

pub fn (mut t NvtxTracer) push_range(name string) {
	if !t.enabled {
		return
	}
	if t.lib_loaded && t.fn_push != unsafe { nil } {
		f := unsafe { FnNvtxRangePushA(t.fn_push) }
		_ = f(name.str)
	}
	t.active_depth++
	t.push_count++
	if t.events.len < 256 {
		t.events << NvtxTraceEvent{
			name:   name
			depth:  t.active_depth
			is_pop: false
		}
	}
}

pub fn (mut t NvtxTracer) pop_range() {
	if !t.enabled {
		return
	}
	if t.active_depth <= 0 {
		t.underflows++
		return
	}
	if t.lib_loaded && t.fn_pop != unsafe { nil } {
		f := unsafe { FnNvtxRangePop(t.fn_pop) }
		_ = f()
	}
	t.active_depth--
	t.pop_count++
	if t.events.len < 256 {
		t.events << NvtxTraceEvent{
			name:   ''
			depth:  t.active_depth
			is_pop: true
		}
	}
}

pub fn (mut t NvtxTracer) close() {
	if t.lib_handle != unsafe { nil } {
		C.dlclose(t.lib_handle)
		t.lib_handle = unsafe { nil }
	}
	t.fn_push = unsafe { nil }
	t.fn_pop = unsafe { nil }
	t.lib_loaded = false
	t.events.clear()
}

pub struct StageTimingStat {
pub mut:
	calls        u64
	total_us     f64
	max_us       f64
	total_tokens u64
}

pub struct LongCtxSample {
pub:
	seq_len    int
	prefill_us f64
	decode_us  f64
}

pub struct TokenizeSample {
pub:
	input_bytes int
	token_count int
	duration_us f64
}

const stage_profiler_max_stages = 256

pub struct StageProfiler {
mut:
	mu &sync.Mutex = sync.new_mutex()
pub mut:
	enabled          bool = true
	stages           map[string]StageTimingStat
	longctx_samples  []LongCtxSample
	tokenize_samples []TokenizeSample
	nvtx             NvtxTracer
}

pub fn new_stage_profiler_with_config(enable_nvtx bool, cfg ProfilerConfig) StageProfiler {
	return StageProfiler{
		mu:               sync.new_mutex()
		enabled:          true
		stages:           map[string]StageTimingStat{}
		longctx_samples:  []LongCtxSample{}
		tokenize_samples: []TokenizeSample{}
		nvtx:             new_nvtx_tracer_with_config(enable_nvtx, cfg)
	}
}

pub fn new_stage_profiler(enable_nvtx bool) StageProfiler {
	return new_stage_profiler_with_config(enable_nvtx, current_profiler_config())
}

fn (mut p StageProfiler) record_stage_locked(stage string, duration_us f64, tokens int) {
	if !p.enabled || stage.len == 0 {
		return
	}
	if stage !in p.stages && p.stages.len >= stage_profiler_max_stages {
		return
	}
	dur := if duration_us > 0.0 { duration_us } else { 0.0 }
	toks := if tokens > 0 { u64(tokens) } else { u64(0) }
	mut st := p.stages[stage]
	st.calls++
	st.total_us += dur
	if dur > st.max_us {
		st.max_us = dur
	}
	st.total_tokens += toks
	p.stages[stage] = st
}

pub fn (mut p StageProfiler) record_stage(stage string, duration_us f64, tokens int) {
	mut mu := p.mu
	mu.@lock()
	p.record_stage_locked(stage, duration_us, tokens)
	mu.unlock()
}

pub fn (mut p StageProfiler) record_longctx_sample(seq_len int, prefill_us f64, decode_us f64) {
	mut mu := p.mu
	mu.@lock()
	defer {
		mu.unlock()
	}
	if !p.enabled {
		return
	}
	if p.longctx_samples.len >= 128 {
		p.longctx_samples.delete(0)
	}
	p.longctx_samples << LongCtxSample{
		seq_len:    if seq_len > 0 { seq_len } else { 0 }
		prefill_us: if prefill_us > 0.0 { prefill_us } else { 0.0 }
		decode_us:  if decode_us > 0.0 { decode_us } else { 0.0 }
	}
}

pub fn (mut p StageProfiler) record_tokenize_sample(input_bytes int, token_count int, duration_us f64) {
	mut mu := p.mu
	mu.@lock()
	defer {
		mu.unlock()
	}
	if !p.enabled {
		return
	}
	if p.tokenize_samples.len >= 128 {
		p.tokenize_samples.delete(0)
	}
	p.tokenize_samples << TokenizeSample{
		input_bytes: if input_bytes > 0 { input_bytes } else { 0 }
		token_count: if token_count > 0 { token_count } else { 0 }
		duration_us: if duration_us > 0.0 { duration_us } else { 0.0 }
	}
	p.record_stage_locked('tokenize', duration_us, token_count)
}

pub fn (mut p StageProfiler) reset() {
	mut mu := p.mu
	mu.@lock()
	p.stages.clear()
	p.longctx_samples.clear()
	p.tokenize_samples.clear()
	mu.unlock()
}

pub fn (mut p StageProfiler) close() {
	mut mu := p.mu
	mu.@lock()
	p.nvtx.close()
	mu.unlock()
}

pub fn (p &StageProfiler) summary_json() string {
	mut mu := p.mu
	mu.@lock()
	defer {
		mu.unlock()
	}
	mut keys := p.stages.keys()
	keys.sort()
	mut sb := strings.new_builder(512)
	sb.write_string('{"stages":{')
	for i, k in keys {
		if i > 0 {
			sb.write_u8(`,`)
		}
		st := p.stages[k]
		avg := if st.calls > 0 { st.total_us / f64(st.calls) } else { 0.0 }
		sb.write_string('"${k}":{"calls":${st.calls},"total_us":${st.total_us:.2f},"avg_us":${avg:.2f},"max_us":${st.max_us:.2f},"tokens":${st.total_tokens}}')
	}
	sb.write_string('},"longctx_count":${p.longctx_samples.len},"tokenize_count":${p.tokenize_samples.len},"nvtx_pushes":${p.nvtx.push_count},"nvtx_pops":${p.nvtx.pop_count}}')
	return sb.str()
}
