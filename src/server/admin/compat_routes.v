module admin

import server.infra
import scheduler
import contracts
import config
import encoding.base64
import json2
import net.http
import strings
import sync
import time

// ============================================================================
// Compatibility, Lifecycle, Multimodal, MCP Hub, Extension Host,
// Observability & Supervisor Watchdog Routes (D1-21..D1-26, D2-12)
// ============================================================================

pub enum ModelResidencyState {
	loaded
	unloaded
	deep_sleep_ckpt
}

pub struct ModelInstanceEntry {
pub mut:
	id         string
	model_name string
	state      string
	vram_mb    int
	created_at i64
}

pub struct HfDownloadJob {
pub mut:
	id         string
	repo_id    string
	revision   string = 'main'
	status     string = 'queued' // queued, downloading, completed, cancelled
	progress   f64
	bytes_done i64
	created_at i64
}

pub struct McpUpstreamServer {
pub mut:
	name          string
	transport     string = 'stdio' // stdio | streamable_http
	endpoint      string
	auto_restart  bool = true
	restart_count int
	max_restarts  int  = 5
	healthy       bool = true
	tools         []string
}

pub struct EngineExtensionEntry {
pub mut:
	id             string
	api_version    string = 'engine-ext-v1'
	service_points []string // SP1, SP2, SP3, SP4
	enabled        bool = true
}

pub struct HarnessRouteDecision {
pub:
	harness         string
	mode            string // direct | auto | consensus
	base_model      string
	target_backend  string // local | cloud_failover
	retry_hollow    bool
	quorum_required bool
}

pub struct LiveRequestRecord {
pub:
	seq          u64
	id           string
	method       string
	path         string
	status_code  int
	latency_ms   f64
	timestamp_ms i64
}

pub struct ControlPlaneModeState {
pub mut:
	laya_enabled     bool
	laya_profile     string = 'balanced'
	narrator_enabled bool
	narrator_voice   string = 'lfm3'
	shadow_enabled   bool
	shadow_sample_pc f64 = 0.0
}

pub struct EngineSupervisorState {
pub mut:
	keep_engine   bool = true
	paused        bool
	restarting    bool
	restart_count u64
	pause_reason  string
	retry_after_s int = 5
}

@[heap]
pub struct P3CompatState {
pub mut:
	mu sync.Mutex
	// D1-21: lifecycle / deep sleep / VRAM / instances / HF downloads
	residency           ModelResidencyState = .loaded
	ckpt_id             string
	ckpt_saved_vram_mb  int
	vram_total_mb       int
	vram_used_mb        int
	elastic_vision_ctrl scheduler.ElasticVisionController = scheduler.new_elastic_vision_controller(1024, 4096, 512, 30000)
	instances           map[string]ModelInstanceEntry
	instances_order     []string
	downloads           map[string]HfDownloadJob
	downloads_order     []string
	// D1-22: generated image store
	image_files       map[string][]u8
	image_files_order []string
	image_files_bytes int
	// D1-23: outbound MCP client hub + tool-media store
	mcp_servers map[string]McpUpstreamServer
	tool_media  map[string][]u8
	// D1-24: engine-ext-v1 host + 400-enum auto-learning
	extensions        map[string]EngineExtensionEntry
	learned_400_map   map[string][]string
	learned_400_order []string
	// D1-25: live request history + persistent settings + histograms + control planes
	request_seq           u64
	request_history       [256]LiveRequestRecord
	request_history_head  int
	request_history_count int
	settings              map[string]string
	ttft_hist_buckets     [8]u64
	ttft_hist_sum_bits    u64
	ttft_hist_count       u64
	tpot_hist_buckets     [8]u64
	tpot_hist_sum_bits    u64
	tpot_hist_count       u64
	itl_hist_buckets      [8]u64
	itl_hist_sum_bits     u64
	itl_hist_count        u64
	queue_hist_buckets    [8]u64
	queue_hist_sum_bits   u64
	queue_hist_count      u64
	slo_state             SloBurnState
	control_modes         ControlPlaneModeState
	kernel_cov_resets     u64
	// D1-26: supervisor watchdog
	supervisor EngineSupervisorState
}

pub fn new_p3_compat_state() &P3CompatState {
	return &P3CompatState{
		instances:       map[string]ModelInstanceEntry{}
		downloads:       map[string]HfDownloadJob{}
		image_files:     map[string][]u8{}
		mcp_servers:     map[string]McpUpstreamServer{}
		tool_media:      map[string][]u8{}
		extensions:      map[string]EngineExtensionEntry{}
		learned_400_map: map[string][]string{}
		settings:        map[string]string{}
	}
}

pub fn p3_compat_state(mut a AdminHandler) &P3CompatState {
	if a.p3_state == unsafe { nil } {
		a.p3_state = new_p3_compat_state()
	}
	return a.p3_state
}

// ---- D1-25 Histogram & Request Recording ----

pub const p3_max_tool_media = 128
pub const p3_request_history_cap = 256
pub const p3_max_image_files = 64
pub const p3_max_image_files_bytes = 32 * 1024 * 1024
pub const p3_max_instances = 64
pub const p3_max_downloads = 128
pub const p3_max_learned_400 = 512

pub fn p3_lru_touch(mut order []string, key string) {
	mut idx := -1
	for i, k in order {
		if k == key {
			idx = i
			break
		}
	}
	if idx >= 0 {
		order.delete(idx)
	}
	order << key
}

pub fn (mut s P3CompatState) enforce_caps_locked() {
	// Reconcile any directly inserted keys into LRU order and enforce hard caps.
	if s.image_files.len > 0 {
		mut seen_img := map[string]bool{}
		mut clean_img := []string{cap: s.image_files.len}
		for k in s.image_files_order {
			if k in s.image_files && k !in seen_img {
				seen_img[k] = true
				clean_img << k
			}
		}
		if clean_img.len < s.image_files.len {
			mut missing := []string{}
			for k, _ in s.image_files {
				if k !in seen_img {
					missing << k
				}
			}
			missing.sort()
			for k in missing {
				clean_img << k
			}
		}
		s.image_files_order = clean_img
		mut total_b := 0
		for _, data in s.image_files {
			total_b += data.len
		}
		s.image_files_bytes = total_b
		for (s.image_files.len > p3_max_image_files || s.image_files_bytes > p3_max_image_files_bytes)
			&& s.image_files_order.len > 0 {
			oldest := s.image_files_order[0]
			s.image_files_order.delete(0)
			if old := s.image_files[oldest] {
				s.image_files_bytes -= old.len
				if s.image_files_bytes < 0 {
					s.image_files_bytes = 0
				}
				s.image_files.delete(oldest)
			}
		}
	} else {
		s.image_files_order = []string{}
		s.image_files_bytes = 0
	}
	if s.instances.len > p3_max_instances {
		mut seen_i := map[string]bool{}
		mut clean_i := []string{cap: s.instances.len}
		for k in s.instances_order {
			if k in s.instances && k !in seen_i {
				seen_i[k] = true
				clean_i << k
			}
		}
		if clean_i.len < s.instances.len {
			mut missing := []string{}
			for k, _ in s.instances {
				if k !in seen_i {
					missing << k
				}
			}
			missing.sort()
			for k in missing {
				clean_i << k
			}
		}
		s.instances_order = clean_i
		for s.instances.len > p3_max_instances && s.instances_order.len > 0 {
			oldest := s.instances_order[0]
			s.instances_order.delete(0)
			s.instances.delete(oldest)
		}
	}
	if s.downloads.len > p3_max_downloads {
		mut seen_d := map[string]bool{}
		mut clean_d := []string{cap: s.downloads.len}
		for k in s.downloads_order {
			if k in s.downloads && k !in seen_d {
				seen_d[k] = true
				clean_d << k
			}
		}
		if clean_d.len < s.downloads.len {
			mut missing := []string{}
			for k, _ in s.downloads {
				if k !in seen_d {
					missing << k
				}
			}
			missing.sort()
			for k in missing {
				clean_d << k
			}
		}
		s.downloads_order = clean_d
		for s.downloads.len > p3_max_downloads && s.downloads_order.len > 0 {
			oldest := s.downloads_order[0]
			s.downloads_order.delete(0)
			s.downloads.delete(oldest)
		}
	}
	if s.learned_400_map.len > p3_max_learned_400 {
		mut seen_l := map[string]bool{}
		mut clean_l := []string{cap: s.learned_400_map.len}
		for k in s.learned_400_order {
			if k in s.learned_400_map && k !in seen_l {
				seen_l[k] = true
				clean_l << k
			}
		}
		if clean_l.len < s.learned_400_map.len {
			mut missing := []string{}
			for k, _ in s.learned_400_map {
				if k !in seen_l {
					missing << k
				}
			}
			missing.sort()
			for k in missing {
				clean_l << k
			}
		}
		s.learned_400_order = clean_l
		for s.learned_400_map.len > p3_max_learned_400 && s.learned_400_order.len > 0 {
			oldest := s.learned_400_order[0]
			s.learned_400_order.delete(0)
			s.learned_400_map.delete(oldest)
		}
	}
}

pub fn (mut s P3CompatState) evict_caches_for_pressure() int {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	evicted := s.image_files.len + s.tool_media.len + s.learned_400_map.len
	s.image_files.clear()
	s.image_files_order = []string{}
	s.image_files_bytes = 0
	s.tool_media.clear()
	s.learned_400_map.clear()
	s.learned_400_order = []string{}
	return evicted
}

// evict_ephemeral_caches_only clears only regenerable learned_400_map entries,
// preserving non-regenerable image_files and tool_media buffers during active traffic.
pub fn (mut s P3CompatState) evict_ephemeral_caches_only() int {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	evicted := s.learned_400_map.len
	s.learned_400_map.clear()
	s.learned_400_order = []string{}
	return evicted
}

pub fn (s &P3CompatState) snapshot_request_history_locked() []LiveRequestRecord {
	if s.request_history_count <= 0 {
		return []LiveRequestRecord{}
	}
	mut out := []LiveRequestRecord{cap: s.request_history_count}
	start := if s.request_history_count < p3_request_history_cap {
		0
	} else {
		s.request_history_head
	}
	for i in 0 .. s.request_history_count {
		out << s.request_history[(start + i) % p3_request_history_cap]
	}
	return out
}

const vllm_ttft_bounds = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 10.0]!
const vllm_tpot_bounds = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]!

pub fn (mut s P3CompatState) observe_vllm_latency(ttft_sec f64, tpot_sec f64) {
	observe_fixed_hist_atomic(mut s.ttft_hist_buckets, &s.ttft_hist_sum_bits, &s.ttft_hist_count,
		vllm_ttft_bounds, ttft_sec)
	observe_fixed_hist_atomic(mut s.tpot_hist_buckets, &s.tpot_hist_sum_bits, &s.tpot_hist_count,
		vllm_tpot_bounds, tpot_sec)
}

pub fn (mut s P3CompatState) observe_latency_histograms(ttft_sec f64, itl_sec f64, queue_sec f64) {
	observe_fixed_hist_atomic(mut s.ttft_hist_buckets, &s.ttft_hist_sum_bits, &s.ttft_hist_count,
		vllm_ttft_bounds, ttft_sec)
	observe_fixed_hist_atomic(mut s.tpot_hist_buckets, &s.tpot_hist_sum_bits, &s.tpot_hist_count,
		vllm_tpot_bounds, itl_sec)
	observe_fixed_hist_atomic(mut s.itl_hist_buckets, &s.itl_hist_sum_bits, &s.itl_hist_count,
		slo_itl_bounds, itl_sec)
	observe_fixed_hist_atomic(mut s.queue_hist_buckets, &s.queue_hist_sum_bits, &s.queue_hist_count,
		slo_queue_bounds, queue_sec)
}

pub fn (mut s P3CompatState) record_slo_outcome(now_s i64, is_error bool) {
	s.mu.@lock()
	s.slo_state.record_outcome(now_s, is_error)
	s.mu.unlock()
}

pub fn (mut s P3CompatState) record_slo_heartbeat(now_s i64, tel_seq u64) {
	s.mu.@lock()
	s.slo_state.record_heartbeat(now_s, tel_seq)
	s.mu.unlock()
}

pub fn (mut s P3CompatState) evaluate_slo_burn_rates(now_s i64) SloBurnSnapshot {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	return s.slo_state.evaluate(now_s)
}

pub fn (mut s P3CompatState) render_vllm_prometheus_histograms() string {
	ttft_b, ttft_sum, ttft_cnt := snapshot_fixed_hist_atomic(&s.ttft_hist_buckets,
		&s.ttft_hist_sum_bits, &s.ttft_hist_count)
	tpot_b, tpot_sum, tpot_cnt := snapshot_fixed_hist_atomic(&s.tpot_hist_buckets,
		&s.tpot_hist_sum_bits, &s.tpot_hist_count)
	itl_b, itl_sum, itl_cnt := snapshot_fixed_hist_atomic(&s.itl_hist_buckets,
		&s.itl_hist_sum_bits, &s.itl_hist_count)
	queue_b, queue_sum, queue_cnt := snapshot_fixed_hist_atomic(&s.queue_hist_buckets,
		&s.queue_hist_sum_bits, &s.queue_hist_count)
	mut sb := strings.new_builder(2048)
	write_fixed_hist_prometheus(mut sb, 'vllm:time_to_first_token_seconds', 'Histogram of time to first token in seconds.',
		vllm_ttft_bounds, ttft_b, ttft_sum, ttft_cnt)
	write_fixed_hist_prometheus(mut sb, 'vllm:time_per_output_token_seconds', 'Histogram of time per output token in seconds.',
		vllm_tpot_bounds, tpot_b, tpot_sum, tpot_cnt)
	write_fixed_hist_prometheus(mut sb, 'es_itl_seconds', 'Fixed-bucket histogram of inter-token latency in seconds.',
		slo_itl_bounds, itl_b, itl_sum, itl_cnt)
	write_fixed_hist_prometheus(mut sb, 'es_queue_wait_seconds', 'Fixed-bucket histogram of request queue/admission wait time in seconds.',
		slo_queue_bounds, queue_b, queue_sum, queue_cnt)
	return sb.str()
}

pub fn (mut s P3CompatState) record_live_request(method string, path string, status_code int, latency_ms f64) {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	now_ms := time.now().unix_milli()
	s.request_seq++
	seq := s.request_seq
	rec := LiveRequestRecord{
		seq:          seq
		id:           'req_${now_ms}_${seq}'
		method:       method
		path:         path
		status_code:  status_code
		latency_ms:   latency_ms
		timestamp_ms: now_ms
	}
	s.request_history[s.request_history_head] = rec
	s.request_history_head = (s.request_history_head + 1) % p3_request_history_cap
	if s.request_history_count < p3_request_history_cap {
		s.request_history_count++
	}
}

// ---- D1-26: Supervisor Watchdog Gate ----

pub fn (mut s P3CompatState) check_supervisor_inference_gate(path string) ?http.Response {
	is_infer := match path {
		'/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages',
		'/v1/v1/messages', '/v1/embeddings', '/v1/rerank', '/v1/decisions', '/v1/systemone',
		'/evaluate', '/v1/extraction', '/extraction' {
			true
		}
		else {
			false
		}
	}
	if !is_infer {
		return none
	}
	s.mu.@lock()
	paused := s.supervisor.paused
	restarting := s.supervisor.restarting
	reason := s.supervisor.pause_reason
	retry_s := if s.supervisor.retry_after_s > 0 { s.supervisor.retry_after_s } else { 5 }
	s.mu.unlock()
	if restarting || paused {
		code := if restarting { 'restarting' } else { 'scheduler_paused' }
		msg := if reason.len > 0 { reason } else { 'Engine supervisor is ${code}; retry shortly' }
		mut resp := infra.err_resp(.service_unavailable, msg, code)
		resp.header.set(.retry_after, '${retry_s}')
		return resp
	}
	return none
}

// ---- D1-24: Harness Routing, Mode Aliases & 400-Enum Auto-Learning ----

pub fn resolve_harness_route(model_in string, harness_hdr string, local_healthy bool) HarnessRouteDecision {
	mut base := model_in.trim_space()
	mut mode := 'direct'
	if base.ends_with('-consensus') {
		mode = 'consensus'
		base = base[..base.len - '-consensus'.len]
	} else if base.ends_with('-auto') {
		mode = 'auto'
		base = base[..base.len - '-auto'.len]
	} else if base.ends_with('-direct') {
		mode = 'direct'
		base = base[..base.len - '-direct'.len]
	}
	hl := harness_hdr.trim_space().to_lower()
	harness := match hl {
		'claude-code', 'claude_code' { 'claude-code' }
		'codex' { 'codex' }
		'hermes' { 'hermes' }
		else { 'generic' }
	}
	target := if local_healthy { 'local' } else { 'cloud_failover' }
	return HarnessRouteDecision{
		harness:         harness
		mode:            mode
		base_model:      base
		target_backend:  target
		retry_hollow:    mode == 'auto' || mode == 'consensus' || harness != 'generic'
		quorum_required: mode == 'consensus'
	}
}

pub fn learn_400_enum_values(err_body string) []string {
	low := err_body.to_lower()
	markers := ['must be one of:', 'allowed values:', 'expected one of:', 'valid values:']
	for mk in markers {
		if idx := low.index(mk) {
			rest := err_body[idx + mk.len..].trim_space()
			// Stop at period or newline or closing paren
			mut end := rest.len
			for i, ch in rest {
				if ch == `\n` || ch == `.` || ch == `)` || ch == `]` {
					end = i
					break
				}
			}
			slice := rest[..end].trim(' []()')
			mut vals := []string{}
			for part in slice.split(',') {
				v := part.trim(' \t\'"`')
				if v.len > 0 && v !in vals {
					vals << v
				}
			}
			if vals.len > 0 {
				return vals
			}
		}
	}
	return []string{}
}

fn is_safe_asset_id(id string) bool {
	if id.len == 0 || id.len > 128 || id.contains('..') || id.contains('/') || id.contains('\\') {
		return false
	}
	for ch in id {
		ok := (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
			|| ch in [`-`, `_`, `.`]
		if !ok {
			return false
		}
	}
	return true
}

// ---- D1-21 Handlers: Lifecycle, Deep Sleep Checkpoint, Elastic VRAM, Instances, HF ----

pub fn resolve_measured_vram_mb(nvml_ok bool, nvml_used_mib u64, nvml_total_mib u64, nvml_reason string, cuda_avail bool, cuda_free_b u64, cuda_total_b u64, cuda_err string) (bool, int, int, string) {
	if nvml_ok && nvml_total_mib > 0 && nvml_used_mib <= nvml_total_mib
		&& nvml_total_mib <= u64(max_int) && nvml_used_mib <= u64(max_int) {
		return true, int(nvml_used_mib), int(nvml_total_mib), ''
	}
	reason := if nvml_reason.len > 0 { nvml_reason } else { 'nvml_unavailable' }
	if cuda_avail {
		if cuda_err.len > 0 {
			return false, 0, 0, '${reason};cuda_mem_info_failed:${cuda_err}'
		}
		if cuda_total_b > 0 && cuda_free_b <= cuda_total_b {
			used_mib := (cuda_total_b - cuda_free_b) / (1024 * 1024)
			total_mib := cuda_total_b / (1024 * 1024)
			if total_mib > 0 && total_mib <= u64(max_int) && used_mib <= u64(max_int) {
				return true, int(used_mib), int(total_mib), ''
			}
		}
		return false, 0, 0, '${reason};cuda_mem_info_invalid'
	}
	return false, 0, 0, reason
}

fn (mut a AdminHandler) sample_measured_vram_mb() (bool, int, int, string) {
	mut nvml_reason := 'nvml_probe_unavailable'
	if a.nvml_probe != unsafe { nil } {
		s := a.nvml_probe.sample()
		if s.available && s.vram_total_mib > 0 {
			ok, used, total, err_reason := resolve_measured_vram_mb(true, s.vram_used_mib,
				s.vram_total_mib, 'nvml_out_of_range', false, 0, 0, '')
			if ok {
				return ok, used, total, ''
			}
			nvml_reason = err_reason
		} else {
			nvml_reason = if s.gated_reason.len > 0 { s.gated_reason } else { 'nvml_unavailable' }
		}
	}
	if a.sched != unsafe { nil } {
		free_b, total_b := a.sched.gpu_mem_info_bytes()
		if total_b > 0 {
			return resolve_measured_vram_mb(false, 0, 0, nvml_reason, true, free_b, total_b, '')
		}
	}
	return resolve_measured_vram_mb(false, 0, 0, nvml_reason, false, 0, 0, '')
}

fn decode_base64_strict_capped(raw string, max_decoded_bytes int) ![]u8 {
	clean := raw.replace('\n', '').replace('\r', '').replace(' ', '').trim_space()
	if clean.len == 0 {
		return []u8{}
	}
	if clean.len % 4 != 0 {
		return error('invalid base64 length')
	}
	mut pad := 0
	if clean.ends_with('==') {
		pad = 2
	} else if clean.ends_with('=') {
		pad = 1
	}
	est_len := (clean.len / 4) * 3 - pad
	if est_len < 0 || est_len > max_decoded_bytes {
		return error('decoded base64 payload exceeds ${max_decoded_bytes} byte limit')
	}
	for i, ch in clean.bytes() {
		ok := (ch >= `A` && ch <= `Z`) || (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`)
			|| ch == `+` || ch == `/` || (ch == `=` && i >= clean.len - pad)
		if !ok {
			return error('invalid base64 character at offset ${i}')
		}
	}
	return base64.decode(clean)
}

fn (mut a AdminHandler) handle_p3_load(req http.Request) http.Response {
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on /load', 'method_not_allowed')
	}
	return err_resp_status(501, 'Dynamic LLM /load is not wired to live GPU weight loader; use /v1/image/models/load for diffusion models', 'unsupported_operation')
}

fn (mut a AdminHandler) handle_p3_unload(req http.Request) http.Response {
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on /unload', 'method_not_allowed')
	}
	return err_resp_status(501, 'Dynamic LLM /unload is not wired to live GPU weight loader; use /v1/image/models/unload for diffusion models', 'unsupported_operation')
}

fn (mut a AdminHandler) handle_p3_deep_sleep_ckpt(_req http.Request, _wake bool) http.Response {
	return err_resp_status(501, 'CUDA checkpoint sleep/wake is not wired to live GPU memory controller', 'unsupported_operation')
}

pub fn (mut a AdminHandler) handle_p3_vram(req http.Request) http.Response {
	if req.method != .get && req.method != .post {
		return infra.err_resp(.method_not_allowed, 'GET or POST required on /v1/vram', 'method_not_allowed')
	}
	mut st := p3_compat_state(mut a)
	ok_vram, live_used, live_total, unavail_reason := a.sample_measured_vram_mb()
	if req.method == .post {
		m := infra.decode_json_object(req.data) or {
			return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if 'vram_total_mb' in m || 'expert_cache_mb' in m {
			return err_resp_status(501, 'Direct vram_total_mb and expert_cache_mb mutations are not wired to live GPU memory controller; use vram_reserve_gib or POST /admin/reallocate', 'unsupported_operation')
		}
		mut applied_reserve := false
		mut cur_cfg := a.cfg_store.snapshot()
		if v := m['vram_reserve_gib'] {
			if !(v is json2.Null) {
				req_res := match v {
					f64 { v }
					f32 { f64(v) }
					int { f64(v) }
					i64 { f64(v) }
					u64 { f64(v) }
					else {
						return infra.err_resp(.bad_request, 'Invalid vram_reserve_gib: must be a number', 'invalid_vram_reserve_gib')
					}
				}
				next_cfg := a.cfg_store.set_vram_reserve_gib(req_res) or {
					return infra.err_resp(.bad_request, 'Invalid vram_reserve_gib: ${err.msg()}', 'invalid_vram_reserve_gib')
				}
				cur_cfg = next_cfg
				if a.set_model_cfg_fn != unsafe { nil } {
					set_fn := a.set_model_cfg_fn
					a.run_serialized(fn [set_fn, next_cfg] () {
						set_fn(next_cfg)
					})
				}
				applied_reserve = true
			}
		}
		st.mu.@lock()
		if ok_vram {
			st.vram_total_mb = live_total
			st.vram_used_mb = live_used
		}
		free_mb := if st.vram_total_mb >= st.vram_used_mb {
			st.vram_total_mb - st.vram_used_mb
		} else {
			0
		}
		ev_state := st.elastic_vision_ctrl.state.str()
		ec_mb := st.elastic_vision_ctrl.expert_cache_mb
		tot := st.vram_total_mb
		used := st.vram_used_mb
		st.mu.unlock()
		eff_res_gib := config.effective_vram_reserve_gib(cur_cfg.vram_reserve_gib,
			f64(tot) / 1024.0)
		return infra.json_resp(.ok, '{"ok":true,"non_draining":true,"vram_measured":${ok_vram},"vram_total_mb":${tot},"vram_used_mb":${used},"vram_free_mb":${free_mb},"expert_cache_mb":${ec_mb},"elastic_vision_state":${infra.jstr(ev_state)},"vram_reserve_gib":${cur_cfg.vram_reserve_gib:.2f},"effective_vram_reserve_gib":${eff_res_gib:.2f},"epoch":${cur_cfg.epoch},"applied":{"vram_reserve_gib":${applied_reserve},"vram_total_mb":false,"expert_cache_mb":false}}')
	}
	st.mu.@lock()
	tot := if ok_vram { live_total } else { st.vram_total_mb }
	used := if ok_vram { live_used } else { st.vram_used_mb }
	res := st.residency.str()
	ec_mb := st.elastic_vision_ctrl.expert_cache_mb
	lent := st.elastic_vision_ctrl.lent_vram_mb
	st.mu.unlock()
	if !ok_vram && tot == 0 {
		return infra.err_resp(.service_unavailable, 'VRAM telemetry unavailable: ${unavail_reason}', 'vram_unavailable')
	}
	free_mb := if tot >= used { tot - used } else { 0 }
	eff_res_gib := config.effective_vram_reserve_gib(a.cfg_store.snapshot().vram_reserve_gib,
		f64(tot) / 1024.0)
	return infra.json_resp(.ok, '{"non_draining":true,"vram_measured":${ok_vram},"residency":${infra.jstr(res)},"vram_total_mb":${tot},"vram_used_mb":${used},"vram_free_mb":${free_mb},"expert_cache_mb":${ec_mb},"vision_lent_vram_mb":${lent},"effective_vram_reserve_gib":${eff_res_gib:.2f}}')
}

fn (mut a AdminHandler) handle_p3_instances(req http.Request, instance_id string) http.Response {
	mut st := p3_compat_state(mut a)
	if req.method == .get {
		st.mu.@lock()
		st.enforce_caps_locked()
		mut items := []string{}
		mut keys := st.instances.keys()
		keys.sort()
		mut workers := []infra.HrwWorkerNode{cap: keys.len}
		for k in keys {
			inst := st.instances[k]
			items << '{"id":${infra.jstr(inst.id)},"model":${infra.jstr(inst.model_name)},"state":${infra.jstr(inst.state)},"vram_mb":${inst.vram_mb},"created_at":${inst.created_at}}'
			if inst.state == 'running' {
				workers << infra.HrwWorkerNode{
					worker_id:       inst.id
					worker_hash:     infra.xxh3_64_mix(u64(inst.created_at))
					ready_gpu_slots: 1
				}
			}
		}
		st.mu.unlock()
		mut pref_inst := ''
		if workers.len > 0 {
			if best := infra.pick_hrw_worker(workers, a.namespace_hash) {
				pref_inst = best.worker_id
			}
		}
		return infra.json_resp(.ok, '{"instances":[${items.join(',')}],"count":${items.len},"preferred_instance":${infra.jstr(pref_inst)}}')
	}
	if req.method == .post || req.method == .delete {
		_ = instance_id
		return err_resp_status(501, 'Instance lifecycle mutation on /api/v1/instances is not wired to a live process manager', 'unsupported_operation')
	}
	return infra.err_resp(.method_not_allowed, 'Method not allowed on /api/v1/instances', 'method_not_allowed')
}

fn (mut a AdminHandler) handle_p3_hf_and_download(req http.Request, path string) http.Response {
	mut st := p3_compat_state(mut a)
	if path == '/api/hf/search' || path == '/api/hf/models' {
		if req.method != .get && req.method != .post {
			return infra.err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
		}
		if req.method == .post && req.data.trim_space().len > 0 {
			_ = infra.decode_json_object(req.data) or {
				return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
		}
		cfg := a.cfg_store.snapshot()
		return infra.json_resp(.ok, '{"models":[{"repo_id":${infra.jstr(cfg.served_name)},"local":true,"format":"safetensors"}]}')
	}
	if path == '/api/download' {
		if req.method == .get {
			st.mu.@lock()
			st.enforce_caps_locked()
			mut jobs := []string{}
			mut keys := st.downloads.keys()
			keys.sort()
			for k in keys {
				j := st.downloads[k]
				jobs << '{"id":${infra.jstr(j.id)},"repo_id":${infra.jstr(j.repo_id)},"revision":${infra.jstr(j.revision)},"status":${infra.jstr(j.status)},"progress":${j.progress:.2f}}'
			}
			st.mu.unlock()
			return infra.json_resp(.ok, '{"downloads":[${jobs.join(',')}]}')
		}
		if req.method == .post {
			return err_resp_status(501, 'Model download queueing on /api/download is not wired to a live downloader', 'unsupported_operation')
		}
		return infra.err_resp(.method_not_allowed, 'GET or POST required on /api/download', 'method_not_allowed')
	}
	return infra.err_resp(.not_found, 'Unknown HF route ${path}', 'not_found')
}

// ---- D1-22 & D2-12 Handlers: Audio ASR/TTS, Diffusion Image Gen/Edit, /doc/extract ----

fn (mut a AdminHandler) handle_p3_audio_transcriptions(req http.Request) http.Response {
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on /v1/audio/transcriptions', 'method_not_allowed')
	}
	max_upload := scheduler.audio_max_upload_bytes()
	// Size rejection MUST come before backend configuration/validation so an oversized
	// body can never trigger backend work or be reported as an invalid_audio 400.
	if req.data.len > max_upload * 2 + 64 * 1024 {
		return infra.err_resp(.request_entity_too_large, 'Audio payload exceeds size limit', 'payload_too_large')
	}
	mut wav_bytes := []u8{}
	mut lang := 'en'
	mut include_mel := false
	if m := infra.decode_json_object(req.data) {
		b64 := (m['audio_base64'] or { m['file_base64'] or { json2.Any('') } }).str().trim_space()
		if lv := m['language'] {
			if !(lv is json2.Null) && lv.str().len > 0 {
				lang = lv.str()
			}
		}
		if ml := m['include_mel'] {
			include_mel = ml.bool()
		}
		if b64.len > 0 {
			wav_bytes = decode_base64_strict_capped(b64, max_upload) or {
				if err.msg().starts_with('decoded base64 payload exceeds') {
					return infra.err_resp(.request_entity_too_large, 'Audio payload exceeds size limit', 'payload_too_large')
				}
				return infra.err_resp(.bad_request, 'Invalid audio_base64 payload', 'invalid_audio_base64')
			}
		}
	} else if req.data.len >= 44 && req.data[0..4] == 'RIFF' {
		if req.data.len > max_upload {
			return infra.err_resp(.request_entity_too_large, 'Audio payload exceeds size limit', 'payload_too_large')
		}
		wav_bytes = req.data.bytes()
	}
	if wav_bytes.len == 0 {
		return infra.err_resp(.bad_request, 'Provide audio_base64 JSON or raw RIFF/WAVE payload', 'missing_audio')
	}
	if wav_bytes.len > max_upload {
		return infra.err_resp(.request_entity_too_large, 'Audio payload exceeds size limit', 'payload_too_large')
	}
	configured := scheduler.configure_asr_backend_from_env() or {
		return infra.err_resp(.bad_request, 'Audio transcription backend is unavailable', 'invalid_audio')
	}
	if !configured {
		return infra.err_resp(.bad_request, 'Audio transcription backend is unavailable', 'invalid_audio')
	}
	res := if include_mel {
		scheduler.transcribe_audio_wav_with_options(wav_bytes, lang, true) or {
			return infra.err_resp(.bad_request, 'Audio transcription request failed', 'invalid_audio')
		}
	} else {
		scheduler.transcribe_audio_wav(wav_bytes, lang) or {
			return infra.err_resp(.bad_request, 'Audio transcription request failed', 'invalid_audio')
		}
	}
	return infra.json_resp(.ok, '{"text":${infra.jstr(res.text)},"language":${infra.jstr(res.language)},"duration":${res.duration_sec:.3f},"sample_rate":${res.sample_rate},"voiced_frames":${res.voiced_frames},"total_frames":${res.total_frames},"include_mel":${include_mel},"mel_frames":${res.mel_frames},"mel_rms":${res.mel_rms:.6f}}')
}

fn (mut a AdminHandler) handle_p3_audio_speech(req http.Request) http.Response {
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on /v1/audio/speech', 'method_not_allowed')
	}
	// Reject oversized bodies before backend configuration/validation.
	if req.data.len > 1024 * 1024 {
		return infra.err_resp(.request_entity_too_large, 'TTS request body exceeds size limit', 'payload_too_large')
	}
	configured := scheduler.configure_tts_backend_from_env() or {
		return infra.err_resp(.bad_request, 'TTS backend is unavailable', 'tts_error')
	}
	if !configured {
		return infra.err_resp(.bad_request, 'TTS backend is unavailable', 'tts_error')
	}
	m := infra.decode_json_object(req.data) or {
		return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	inp := (m['input'] or { json2.Any('') }).str()
	voice := (m['voice'] or { json2.Any('lfm3') }).str()
	speed := if sv := m['speed'] { sv.f64() } else { 1.0 }
	sr := if srv := m['sample_rate'] { srv.int() } else { 16000 }
	wav := scheduler.synthesize_tts_lfm3_wav(inp, voice, sr, speed) or {
		return infra.err_resp(.bad_request, 'TTS synthesis request failed', 'tts_error')
	}
	mut resp := http.Response{
		status_code: int(http.Status.ok)
		body:        wav.bytestr()
	}
	resp.set_version(.v1_1)
	resp.set_status(.ok)
	resp.header.set(.content_type, 'audio/wav')
	resp.header.set(.content_length, '${wav.len}')
	return resp
}

fn (mut a AdminHandler) handle_p3_images(req http.Request, path string) http.Response {
	mut st := p3_compat_state(mut a)
	if path.starts_with('/v1/images/files/') {
		if req.method != .get {
			return infra.err_resp(.method_not_allowed, 'GET required on /v1/images/files/*', 'method_not_allowed')
		}
		img_id := path.all_after('/v1/images/files/').trim_space()
		if !is_safe_asset_id(img_id) {
			return infra.err_resp(.bad_request, 'Invalid image file id', 'invalid_image_id')
		}
		st.mu.@lock()
		st.enforce_caps_locked()
		data := st.image_files[img_id] or { []u8{} }
		if data.len > 0 {
			p3_lru_touch(mut st.image_files_order, img_id)
		}
		st.mu.unlock()
		if data.len == 0 {
			return infra.err_resp(.not_found, 'Image not found', 'image_not_found')
		}
		mut resp := http.Response{
			status_code: int(http.Status.ok)
			body:        data.bytestr()
		}
		resp.set_version(.v1_1)
		resp.set_status(.ok)
		resp.header.set(.content_type, 'image/bmp')
		resp.header.set(.content_length, '${data.len}')
		return resp
	}
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on ${path}', 'method_not_allowed')
	}
	return infra.err_resp(.service_unavailable, 'Image diffusion backend is not loaded', 'image_engine_unavailable')
}

fn (mut a AdminHandler) handle_p3_doc_extract(req http.Request) http.Response {
	if req.method != .post {
		return infra.err_resp(.method_not_allowed, 'POST required on /doc/extract', 'method_not_allowed')
	}
	m := infra.decode_json_object(req.data) or {
		return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	fname := (m['filename'] or { json2.Any('doc.txt') }).str()
	mime := (m['mime'] or { json2.Any('') }).str()
	b64 := (m['content_base64'] or { json2.Any('') }).str()
	raw := if b64.len > 0 {
		decode_base64_strict_capped(b64, 16 * 1024 * 1024) or {
			return infra.err_resp(.bad_request, err.msg(), 'invalid_doc_base64')
		}
	} else {
		(m['content'] or { json2.Any('') }).str().bytes()
	}
	res := scheduler.extract_document(fname, mime, raw, contracts.DocExtractLimits{}) or {
		return infra.err_resp(.bad_request, err.msg(), 'doc_extract_rejected')
	}
	mut sc_strs := []string{}
	for p in res.scanned_pages {
		sc_strs << '${p}'
	}
	mut w_strs := []string{}
	for w in res.warnings {
		w_strs << infra.jstr(w)
	}
	return infra.json_resp(.ok, '{"doc_type":${infra.jstr(res.doc_type)},"text":${infra.jstr(res.text)},"page_count":${res.page_count},"scanned_pages":[${sc_strs.join(',')}],"needs_ocr":${res.needs_ocr},"warnings":[${w_strs.join(',')}]}')
}

// ---- D1-23 Handlers: Outbound MCP Client Hub + /tool-media/ ----

pub fn (mut a AdminHandler) handle_p3_mcp_hub(req http.Request, path string) http.Response {
	mut st := p3_compat_state(mut a)
	if path == '/v1/mcp/hub/servers' {
		if req.method == .get {
			st.mu.@lock()
			mut arr := []string{}
			mut ks := st.mcp_servers.keys()
			ks.sort()
			for k in ks {
				sv := st.mcp_servers[k]
				arr << '{"name":${infra.jstr(sv.name)},"transport":${infra.jstr(sv.transport)},"endpoint":${infra.jstr(sv.endpoint)},"auto_restart":${sv.auto_restart},"restart_count":${sv.restart_count},"max_restarts":${sv.max_restarts},"healthy":${sv.healthy}}'
			}
			st.mu.unlock()
			return infra.json_resp(.ok, '{"servers":[${arr.join(',')}],"count":${arr.len}}')
		}
		if req.method == .post {
			return err_resp_status(501, 'Outbound MCP hub server registration is not wired to a live MCP client supervisor', 'unsupported_operation')
		}
		return infra.err_resp(.method_not_allowed, 'GET or POST required on /v1/mcp/hub/servers', 'method_not_allowed')
	}
	if path == '/v1/mcp/hub/restart' {
		if req.method != .post {
			return infra.err_resp(.method_not_allowed, 'POST required on /v1/mcp/hub/restart', 'method_not_allowed')
		}
		return err_resp_status(501, 'Outbound MCP hub server restart is not wired to a live MCP client supervisor', 'unsupported_operation')
	}
	if path.starts_with('/tool-media/') {
		media_id := path.all_after('/tool-media/').trim_space()
		if !is_safe_asset_id(media_id) {
			return infra.err_resp(.bad_request, 'Invalid tool-media id', 'invalid_media_id')
		}
		if req.method == .post {
			max_item_bytes := 4 * 1024 * 1024
			max_total_bytes := 64 * 1024 * 1024
			if req.data.len > max_item_bytes {
				return infra.err_resp(.request_entity_too_large, 'tool-media payload exceeds ${max_item_bytes} bytes', 'payload_too_large')
			}
			st.mu.@lock()
			if media_id !in st.tool_media && st.tool_media.len >= p3_max_tool_media {
				st.mu.unlock()
				return infra.err_resp(.too_many_requests, 'tool-media store capacity reached (${p3_max_tool_media})', 'capacity_exceeded')
			}
			mut total_bytes := i64(req.data.len)
			for tk, tv in st.tool_media {
				if tk != media_id {
					total_bytes += i64(tv.len)
				}
			}
			if total_bytes > i64(max_total_bytes) {
				st.mu.unlock()
				return infra.err_resp(.request_entity_too_large, 'tool-media aggregate memory budget (64 MiB) exceeded', 'capacity_exceeded')
			}
			st.tool_media[media_id] = req.data.bytes()
			st.enforce_caps_locked()
			st.mu.unlock()
			return infra.json_resp(.ok, '{"ok":true,"id":${infra.jstr(media_id)},"bytes":${req.data.len}}')
		}
		if req.method == .get {
			st.mu.@lock()
			data := st.tool_media[media_id] or { []u8{} }
			st.mu.unlock()
			if data.len == 0 {
				return infra.err_resp(.not_found, 'tool-media asset not found', 'not_found')
			}
			mut resp := http.Response{
				status_code: int(http.Status.ok)
				body:        data.bytestr()
			}
			resp.set_version(.v1_1)
			resp.set_status(.ok)
			resp.header.set(.content_type, 'application/octet-stream')
			resp.header.set(.content_length, '${data.len}')
			return resp
		}
		return infra.err_resp(.method_not_allowed, 'GET or POST required on /tool-media/*', 'method_not_allowed')
	}
	return infra.err_resp(.not_found, 'Unknown MCP hub route ${path}', 'not_found')
}

// ---- D1-24 Handlers: engine-ext-v1 Extensions & Harness Proxy ----

fn (mut a AdminHandler) handle_p3_extensions_and_proxy(req http.Request, path string) http.Response {
	mut st := p3_compat_state(mut a)
	if path == '/v1/extensions' {
		if req.method == .get {
			st.mu.@lock()
			mut arr := []string{}
			mut ks := st.extensions.keys()
			ks.sort()
			for k in ks {
				e := st.extensions[k]
				mut sps := []string{}
				for sp in e.service_points {
					sps << infra.jstr(sp)
				}
				arr << '{"id":${infra.jstr(e.id)},"api_version":${infra.jstr(e.api_version)},"service_points":[${sps.join(',')}],"enabled":${e.enabled}}'
			}
			st.mu.unlock()
			return infra.json_resp(.ok, '{"extensions":[${arr.join(',')}],"count":${arr.len}}')
		}
		if req.method == .post {
			return err_resp_status(501, 'Extension host registration on /v1/extensions is not wired to live service-point hooks', 'unsupported_operation')
		}
		return infra.err_resp(.method_not_allowed, 'GET or POST required on /v1/extensions', 'method_not_allowed')
	}
	if path == '/v1/proxy/route' {
		if req.method != .post {
			return infra.err_resp(.method_not_allowed, 'POST required on /v1/proxy/route', 'method_not_allowed')
		}
		m := infra.decode_json_object(req.data) or {
			return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		mdl := (m['model'] or { json2.Any(a.cfg_store.snapshot().served_name) }).str()
		har := (m['harness'] or { json2.Any('') }).str()
		local_ok := if lh := m['local_healthy'] { lh.bool() } else { true }
		dec := resolve_harness_route(mdl, har, local_ok)
		return infra.json_resp(.ok, '{"harness":${infra.jstr(dec.harness)},"mode":${infra.jstr(dec.mode)},"base_model":${infra.jstr(dec.base_model)},"target_backend":${infra.jstr(dec.target_backend)},"retry_hollow":${dec.retry_hollow},"quorum_required":${dec.quorum_required}}')
	}
	if path == '/v1/proxy/learn-400' {
		if req.method != .post {
			return infra.err_resp(.method_not_allowed, 'POST required on /v1/proxy/learn-400', 'method_not_allowed')
		}
		mut detail := '400-enum auto-learning on /v1/proxy/learn-400 is not wired to live upstream proxy rewriting'
		if m := infra.decode_json_object(req.data) {
			err_msg := (m['error_body'] or { json2.Any('') }).str()
			vals := learn_400_enum_values(err_msg)
			if vals.len > 0 {
				detail = '${detail} (parsed ${vals.len} candidate value(s) but proxy persistence is disabled)'
			}
		}
		return err_resp_status(501, detail, 'unsupported_operation')
	}
	return infra.err_resp(.not_found, 'Unknown extension/proxy route ${path}', 'not_found')
}

// ---- D1-25 Handlers: Request History, Settings, Debug, OpenAPI, Laya/Narrator/Shadow ----

fn (mut a AdminHandler) handle_p3_observability(req http.Request, path string, query map[string]string) http.Response {
	mut st := p3_compat_state(mut a)
	match path {
		'/api/requests' {
			if req.method != .get {
				return infra.err_resp(.method_not_allowed, 'GET required on /api/requests', 'method_not_allowed')
			}
			st.mu.@lock()
			recs := st.snapshot_request_history_locked()
			st.mu.unlock()
			mut arr := []string{cap: recs.len}
			for r in recs {
				arr << '{"id":${infra.jstr(r.id)},"method":${infra.jstr(r.method)},"path":${infra.jstr(r.path)},"status_code":${r.status_code},"latency_ms":${r.latency_ms:.3f},"timestamp_ms":${r.timestamp_ms}}'
			}
			return infra.json_resp(.ok, '{"requests":[${arr.join(',')}],"count":${arr.len}}')
		}
		'/settings', '/config' {
			if req.method == .post {
				return err_resp_status(501, 'Runtime settings mutation via ${path} is not wired; use POST /admin/knobs', 'unsupported_operation')
			}
			if req.method != .get {
				return infra.err_resp(.method_not_allowed, 'GET or POST required on ${path}', 'method_not_allowed')
			}
			st.mu.@lock()
			mut pairs := []string{}
			mut ks := st.settings.keys()
			ks.sort()
			for k in ks {
				pairs << '${infra.jstr(k)}:${infra.jstr(st.settings[k])}'
			}
			st.mu.unlock()
			return infra.json_resp(.ok, '{"settings":{${pairs.join(',')}}}')
		}
		'/debug/profile' {
			if req.method != .get && req.method != .head {
				return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /debug/profile', 'method_not_allowed')
			}
			want_counters := (query['counters'] or { '0' }) == '1'
			cfg := a.cfg_store.snapshot()
			ms := a.read_metrics_snapshot()
			reqs := ms.requests_total
			ptoks := ms.prompt_tokens_total
			ctoks := ms.completion_tokens_total
			counters_json := if want_counters {
				',"counters":{"requests_total":${reqs},"prompt_tokens_total":${ptoks},"completion_tokens_total":${ctoks}}'
			} else {
				''
			}
			return infra.json_resp(.ok, '{"profile_stages":${cfg.profile_stages},"epoch":${cfg.epoch}${counters_json}}')
		}
		'/debug/ecu' {
			if req.method != .get && req.method != .head {
				return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /debug/ecu', 'method_not_allowed')
			}
			cfg := a.cfg_store.snapshot()
			return infra.json_resp(.ok, '{"power_mode":${infra.jstr(cfg.power_mode)},"ecu_active":${a.ecu != unsafe { nil }}}')
		}
		'/debug/kernel-coverage/reset' {
			if req.method != .post {
				return infra.err_resp(.method_not_allowed, 'POST required on /debug/kernel-coverage/reset', 'method_not_allowed')
			}
			if req.data.trim_space().len > 0 {
				_ = infra.decode_json_object(req.data) or {
					return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
			}
			if a.kernel_watchdog != unsafe { nil } {
				a.kernel_watchdog.reset()
			}
			st.mu.@lock()
			st.kernel_cov_resets++
			rc := st.kernel_cov_resets
			st.mu.unlock()
			return infra.json_resp(.ok, '{"ok":true,"reset_count":${rc}}')
		}
		'/debug/traces/recent' {
			if req.method != .get && req.method != .head {
				return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /debug/traces/recent', 'method_not_allowed')
			}
			since_seq := (query['since'] or { '0' }).u64()
			raw_limit := (query['limit'] or { '32' }).int()
			limit := if raw_limit <= 0 {
				32
			} else if raw_limit > 256 {
				256
			} else {
				raw_limit
			}
			st.mu.@lock()
			recs := st.snapshot_request_history_locked()
			st.mu.unlock()
			mut filtered := []LiveRequestRecord{}
			if since_seq > 0 {
				for r in recs {
					if r.seq > since_seq {
						filtered << r
						if filtered.len >= limit {
							break
						}
					}
				}
			} else {
				start := if recs.len > limit { recs.len - limit } else { 0 }
				for i := start; i < recs.len; i++ {
					filtered << recs[i]
				}
			}
			mut arr := []string{cap: filtered.len}
			mut next_cursor := since_seq
			for r in filtered {
				arr << '{"seq":${r.seq},"trace_id":${infra.jstr(r.id)},"path":${infra.jstr(r.path)},"status":${r.status_code},"latency_ms":${r.latency_ms:.3f}}'
				if r.seq > next_cursor {
					next_cursor = r.seq
				}
			}
			return infra.json_resp(.ok, '{"traces":[${arr.join(',')}],"count":${arr.len},"next_cursor":${next_cursor}}')
		}
		'/openapi.json' {
			if req.method != .get && req.method != .head {
				return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /openapi.json', 'method_not_allowed')
			}
			return infra.json_resp(.ok, '{"openapi":"3.1.0","info":{"title":"Engine-Synthesis-V API","version":"1.0.0"},"paths":{"/v1/chat/completions":{"post":{}},"/v1/completions":{"post":{}},"/v1/messages":{"post":{}},"/v1/responses":{"post":{}},"/v1/audio/transcriptions":{"post":{}},"/v1/audio/speech":{"post":{}},"/v1/images/generations":{"post":{}},"/v1/images/edits":{"post":{}},"/doc/extract":{"post":{}},"/v1/vram":{"get":{},"post":{}},"/v1/supervisor/status":{"get":{}},"/metrics":{"get":{}}}}')
		}
		'/v1/laya/control', '/v1/narrator/control', '/v1/shadow/control' {
			if req.method == .post {
				return err_resp_status(501, 'Control plane mutator ${path} is not wired to live engine subsystem', 'unsupported_operation')
			}
			if req.method != .get && req.method != .head {
				return infra.err_resp(.method_not_allowed, 'GET, HEAD, or POST required on ${path}', 'method_not_allowed')
			}
			st.mu.@lock()
			cm := st.control_modes
			st.mu.unlock()
			return infra.json_resp(.ok, '{"laya":{"enabled":${cm.laya_enabled},"profile":${infra.jstr(cm.laya_profile)}},"narrator":{"enabled":${cm.narrator_enabled},"voice":${infra.jstr(cm.narrator_voice)}},"shadow":{"enabled":${cm.shadow_enabled},"sample_pct":${cm.shadow_sample_pc:.2f}}}')
		}
		else {
			return infra.err_resp(.not_found, 'Unknown observability route ${path}', 'not_found')
		}
	}
}

// ---- D1-26 Handlers: Supervisor Watchdog Pause / Resume / Restart ----

fn (mut a AdminHandler) handle_p3_supervisor(req http.Request, path string) http.Response {
	mut st := p3_compat_state(mut a)
	match path {
		'/v1/supervisor/status' {
			if req.method != .get && req.method != .head {
				return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /v1/supervisor/status', 'method_not_allowed')
			}
			st.mu.@lock()
			sv := st.supervisor
			st.mu.unlock()
			return infra.json_resp(.ok, '{"keep_engine":${sv.keep_engine},"paused":${sv.paused},"restarting":${sv.restarting},"restart_count":${sv.restart_count},"pause_reason":${infra.jstr(sv.pause_reason)},"retry_after_s":${sv.retry_after_s}}')
		}
		'/v1/supervisor/pause' {
			if req.method != .post {
				return infra.err_resp(.method_not_allowed, 'POST required', 'method_not_allowed')
			}
			mut reason := 'maintenance_pause'
			if req.data.trim_space().len > 0 {
				m := infra.decode_json_object(req.data) or {
					return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
				if rv := m['reason'] {
					if rv.str().len > 0 {
						reason = rv.str()
					}
				}
			}
			st.mu.@lock()
			st.supervisor.paused = true
			st.supervisor.pause_reason = reason
			st.mu.unlock()
			return infra.json_resp(.ok, '{"ok":true,"paused":true,"reason":${infra.jstr(reason)}}')
		}
		'/v1/supervisor/resume' {
			if req.method != .post {
				return infra.err_resp(.method_not_allowed, 'POST required', 'method_not_allowed')
			}
			if req.data.trim_space().len > 0 {
				_ = infra.decode_json_object(req.data) or {
					return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
			}
			st.mu.@lock()
			st.supervisor.paused = false
			st.supervisor.restarting = false
			st.supervisor.pause_reason = ''
			st.mu.unlock()
			return infra.json_resp(.ok, '{"ok":true,"paused":false,"restarting":false}')
		}
		'/v1/supervisor/restart' {
			if req.method != .post {
				return infra.err_resp(.method_not_allowed, 'POST required', 'method_not_allowed')
			}
			return err_resp_status(501, 'Self-restart is not wired to supervisor process manager; use systemd restart or /v1/supervisor/pause', 'unsupported_operation')
		}
		else {
			return infra.err_resp(.not_found, 'Unknown supervisor route ${path}', 'not_found')
		}
	}
}

// Central compatibility route dispatcher wired into Handler.handle_route.
pub fn (mut a AdminHandler) try_handle_p3_route(req http.Request, path string, query map[string]string) ?http.Response {
	match path {
		'/load' { return a.handle_p3_load(req) }
		'/unload' { return a.handle_p3_unload(req) }
		'/sleep/checkpoint' { return a.handle_p3_deep_sleep_ckpt(req, false) }
		'/wake/checkpoint' { return a.handle_p3_deep_sleep_ckpt(req, true) }
		'/v1/vram' { return a.handle_p3_vram(req) }
		'/api/v1/instances' { return a.handle_p3_instances(req, '') }
		'/api/hf/search', '/api/hf/models', '/api/download' {
			return a.handle_p3_hf_and_download(req, path)
		}
		'/v1/audio/transcriptions' { return a.handle_p3_audio_transcriptions(req) }
		'/v1/audio/speech' { return a.handle_p3_audio_speech(req) }
		'/v1/images/generations', '/v1/images/edits' { return a.handle_p3_images(req, path) }
		'/doc/extract' { return a.handle_p3_doc_extract(req) }
		'/v1/mcp/hub/servers', '/v1/mcp/hub/restart' { return a.handle_p3_mcp_hub(req, path) }
		'/v1/extensions', '/v1/proxy/route', '/v1/proxy/learn-400' {
			return a.handle_p3_extensions_and_proxy(req, path)
		}
		'/api/requests', '/settings', '/config', '/debug/profile', '/debug/ecu',
		'/debug/kernel-coverage/reset',
		'/debug/traces/recent', '/openapi.json', '/v1/laya/control', '/v1/narrator/control',
		'/v1/shadow/control' {
			return a.handle_p3_observability(req, path, query)
		}
		'/v1/supervisor/status', '/v1/supervisor/pause', '/v1/supervisor/resume',
		'/v1/supervisor/restart' {
			return a.handle_p3_supervisor(req, path)
		}
		else {
			if path.starts_with('/api/v1/instances/') {
				return a.handle_p3_instances(req, path.all_after('/api/v1/instances/'))
			}
			if path.starts_with('/v1/images/files/') {
				return a.handle_p3_images(req, path)
			}
			if path.starts_with('/tool-media/') {
				return a.handle_p3_mcp_hub(req, path)
			}
			if a.try_handle_runtime_integration_route_fn != unsafe { nil } {
				if resp := a.try_handle_runtime_integration_route_fn(req, path, query) {
					return resp
				}
			}
			return none
		}
	}
}
