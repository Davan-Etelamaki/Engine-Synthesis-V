module server

import config
import crypto.sha256
import encoding.base64
import json2
import math
import multimodal
import net.http
import os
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
	elastic_vision_ctrl multimodal.ElasticVisionController = multimodal.new_elastic_vision_controller(1024, 4096, 512, 30000)
	instances           map[string]ModelInstanceEntry
	downloads           map[string]HfDownloadJob
	// D1-22: generated image store
	image_files map[string][]u8
	// D1-23: outbound MCP client hub + tool-media store
	mcp_servers map[string]McpUpstreamServer
	tool_media  map[string][]u8
	// D1-24: engine-ext-v1 host + 400-enum auto-learning
	extensions      map[string]EngineExtensionEntry
	learned_400_map map[string][]string
	// D1-25: live request history + persistent settings + histograms + control planes
	request_seq       u64
	request_history   []LiveRequestRecord
	settings          map[string]string
	ttft_hist_buckets [8]u64
	ttft_hist_sum     f64
	ttft_hist_count   u64
	tpot_hist_buckets [8]u64
	tpot_hist_sum     f64
	tpot_hist_count   u64
	control_modes     ControlPlaneModeState
	kernel_cov_resets u64
	// D1-26: supervisor watchdog
	supervisor EngineSupervisorState
}

const global_p3_state = &P3CompatState{
	instances:       map[string]ModelInstanceEntry{}
	downloads:       map[string]HfDownloadJob{}
	image_files:     map[string][]u8{}
	mcp_servers:     map[string]McpUpstreamServer{}
	tool_media:      map[string][]u8{}
	extensions:      map[string]EngineExtensionEntry{}
	learned_400_map: map[string][]string{}
	settings:        map[string]string{}
}

pub fn p3_compat_state() &P3CompatState {
	return unsafe { global_p3_state }
}

// ---- D1-25 Histogram & Request Recording ----

const p3_max_instances = 64
const p3_max_downloads = 128
const p3_max_mcp_servers = 64
const p3_max_tool_media = 128
const p3_max_extensions = 64
const p3_max_learned_400 = 128
const p3_max_settings = 256

const vllm_ttft_bounds = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 10.0]!
const vllm_tpot_bounds = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]!

pub fn (mut s P3CompatState) observe_vllm_latency(ttft_sec f64, tpot_sec f64) {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	if ttft_sec >= 0.0 {
		s.ttft_hist_sum += ttft_sec
		s.ttft_hist_count++
		for i, b in vllm_ttft_bounds {
			if ttft_sec <= b {
				s.ttft_hist_buckets[i]++
			}
		}
	}
	if tpot_sec >= 0.0 {
		s.tpot_hist_sum += tpot_sec
		s.tpot_hist_count++
		for i, b in vllm_tpot_bounds {
			if tpot_sec <= b {
				s.tpot_hist_buckets[i]++
			}
		}
	}
}

pub fn (mut s P3CompatState) render_vllm_prometheus_histograms() string {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	mut sb := strings.new_builder(1024)
	sb.write_string('# HELP vllm:time_to_first_token_seconds Histogram of time to first token in seconds.\n')
	sb.write_string('# TYPE vllm:time_to_first_token_seconds histogram\n')
	for i, b in vllm_ttft_bounds {
		sb.write_string('vllm:time_to_first_token_seconds_bucket{le="${b:.3f}"} ${s.ttft_hist_buckets[i]}\n')
	}
	sb.write_string('vllm:time_to_first_token_seconds_bucket{le="+Inf"} ${s.ttft_hist_count}\n')
	sb.write_string('vllm:time_to_first_token_seconds_sum ${s.ttft_hist_sum:.6f}\n')
	sb.write_string('vllm:time_to_first_token_seconds_count ${s.ttft_hist_count}\n')
	sb.write_string('# HELP vllm:time_per_output_token_seconds Histogram of time per output token in seconds.\n')
	sb.write_string('# TYPE vllm:time_per_output_token_seconds histogram\n')
	for i, b in vllm_tpot_bounds {
		sb.write_string('vllm:time_per_output_token_seconds_bucket{le="${b:.3f}"} ${s.tpot_hist_buckets[i]}\n')
	}
	sb.write_string('vllm:time_per_output_token_seconds_bucket{le="+Inf"} ${s.tpot_hist_count}\n')
	sb.write_string('vllm:time_per_output_token_seconds_sum ${s.tpot_hist_sum:.6f}\n')
	sb.write_string('vllm:time_per_output_token_seconds_count ${s.tpot_hist_count}\n')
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
	s.request_history << rec
	if s.request_history.len > 256 {
		s.request_history = s.request_history[s.request_history.len - 256..].clone()
	}
}

// ---- D1-26: Supervisor Watchdog Gate ----

pub fn (mut s P3CompatState) check_supervisor_inference_gate(path string) ?http.Response {
	is_infer := path in ['/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages',
		'/v1/v1/messages', '/v1/embeddings', '/v1/rerank']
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
		mut resp := err_resp(.service_unavailable, msg, code)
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

fn validate_hf_repo_id(repo_id string) ! {
	r := repo_id.trim_space()
	if r.len < 3 || r.len > 128 {
		return error('invalid HF repo_id length')
	}
	if r.contains('..') || r.starts_with('/') || r.contains('\\') || r.contains('://') {
		return error('unsafe HF repo_id rejected')
	}
	parts := r.split('/')
	if parts.len != 2 || parts[0].len == 0 || parts[1].len == 0 {
		return error('HF repo_id must be org/model')
	}
	for ch in r {
		ok := (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
			|| ch in [`/`, `-`, `_`, `.`]
		if !ok {
			return error('invalid character in HF repo_id')
		}
	}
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

fn (mut h Handler) sample_measured_vram_mb() (bool, int, int, string) {
	if h.nvml_probe == unsafe { nil } {
		return false, 0, 0, 'nvml_probe_unavailable'
	}
	s := h.nvml_probe.sample()
	if !s.available || s.vram_total_mib <= 0 {
		reason := if s.gated_reason.len > 0 { s.gated_reason } else { 'nvml_unavailable' }
		return false, 0, 0, reason
	}
	return true, int(s.vram_used_mib), int(s.vram_total_mib), ''
}

fn validate_mcp_stdio_endpoint(endpoint string) ! {
	allow_raw := os.getenv('ESV_MCP_STDIO_ALLOWLIST').trim_space()
	if allow_raw.len == 0 {
		return error('stdio MCP transport disabled: ESV_MCP_STDIO_ALLOWLIST is not configured')
	}
	if !os.is_abs_path(endpoint) || endpoint.contains('..') || endpoint.contains('\x00')
		|| endpoint.contains('\r') || endpoint.contains('\n') {
		return error('stdio MCP endpoint must be a canonical absolute executable path')
	}
	clean := os.real_path(endpoint)
	if !os.is_abs_path(clean) || !os.is_executable(clean) {
		return error('stdio MCP endpoint is not an executable file')
	}
	for entry in allow_raw.split(',') {
		cand := entry.trim_space()
		if cand.len == 0 || !os.is_abs_path(cand) {
			continue
		}
		if os.real_path(cand) == clean || cand == endpoint {
			return
		}
	}
	return error('stdio MCP endpoint is not in ESV_MCP_STDIO_ALLOWLIST')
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

fn (mut h Handler) handle_p3_load(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /load', 'method_not_allowed')
	}
	return err_resp_status(501, 'Dynamic LLM /load is not wired to live GPU weight loader; use /v1/image/models/load for diffusion models', 'unsupported_operation')
}

fn (mut h Handler) handle_p3_unload(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /unload', 'method_not_allowed')
	}
	return err_resp_status(501, 'Dynamic LLM /unload is not wired to live GPU weight loader; use /v1/image/models/unload for diffusion models', 'unsupported_operation')
}

fn (mut h Handler) handle_p3_deep_sleep_ckpt(_req http.Request, _wake bool) http.Response {
	return err_resp_status(501, 'CUDA checkpoint sleep/wake is not wired to live GPU memory controller', 'unsupported_operation')
}

fn (mut h Handler) handle_p3_vram(req http.Request) http.Response {
	mut st := p3_compat_state()
	ok_vram, live_used, live_total, unavail_reason := h.sample_measured_vram_mb()
	if req.method == .post {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		mut applied_reserve := false
		mut cur_cfg := h.cfg_store.snapshot()
		if v := m['vram_reserve_gib'] {
			if !(v is json2.Null) {
				req_res := match v {
					f64 { v }
					f32 { f64(v) }
					int { f64(v) }
					i64 { f64(v) }
					u64 { f64(v) }
					else { return err_resp(.bad_request, 'Invalid vram_reserve_gib: must be a number', 'invalid_vram_reserve_gib') }
				}
				next_cfg := h.cfg_store.set_vram_reserve_gib(req_res) or {
					return err_resp(.bad_request, 'Invalid vram_reserve_gib: ${err.msg()}', 'invalid_vram_reserve_gib')
				}
				cur_cfg = next_cfg
				applied_reserve = true
			}
		}
		mut applied_total := false
		mut applied_expert := false
		st.mu.@lock()
		if ok_vram {
			st.vram_total_mb = live_total
			st.vram_used_mb = live_used
		}
		if v := m['vram_total_mb'] {
			if v.int() > 0 {
				st.vram_total_mb = v.int()
				applied_total = true
			}
		}
		if v := m['expert_cache_mb'] {
			if v.int() >= 0 {
				st.elastic_vision_ctrl.expert_cache_mb = v.int()
				applied_expert = true
			}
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
		return json_resp(.ok, '{"ok":true,"non_draining":true,"vram_measured":${ok_vram},"vram_total_mb":${tot},"vram_used_mb":${used},"vram_free_mb":${free_mb},"expert_cache_mb":${ec_mb},"elastic_vision_state":${jstr(ev_state)},"vram_reserve_gib":${cur_cfg.vram_reserve_gib:.2f},"effective_vram_reserve_gib":${eff_res_gib:.2f},"epoch":${cur_cfg.epoch},"applied":{"vram_reserve_gib":${applied_reserve},"vram_total_mb":${applied_total},"expert_cache_mb":${applied_expert}}}')
	}
	if req.method != .get {
		return err_resp(.method_not_allowed, 'GET or POST required on /v1/vram', 'method_not_allowed')
	}
	st.mu.@lock()
	if ok_vram {
		st.vram_total_mb = live_total
		st.vram_used_mb = live_used
	}
	tot := st.vram_total_mb
	used := st.vram_used_mb
	res := st.residency.str()
	ec_mb := st.elastic_vision_ctrl.expert_cache_mb
	lent := st.elastic_vision_ctrl.lent_vram_mb
	st.mu.unlock()
	if !ok_vram && tot == 0 {
		return err_resp(.service_unavailable, 'VRAM telemetry unavailable: ${unavail_reason}', 'vram_unavailable')
	}
	free_mb := if tot >= used { tot - used } else { 0 }
	eff_res_gib := config.effective_vram_reserve_gib(h.cfg_store.snapshot().vram_reserve_gib,
		f64(tot) / 1024.0)
	return json_resp(.ok, '{"non_draining":true,"vram_measured":${ok_vram},"residency":${jstr(res)},"vram_total_mb":${tot},"vram_used_mb":${used},"vram_free_mb":${free_mb},"expert_cache_mb":${ec_mb},"vision_lent_vram_mb":${lent},"effective_vram_reserve_gib":${eff_res_gib:.2f}}')
}

fn (mut h Handler) handle_p3_instances(req http.Request, instance_id string) http.Response {
	mut st := p3_compat_state()
	if req.method == .get {
		st.mu.@lock()
		mut items := []string{}
		mut keys := st.instances.keys()
		keys.sort()
		mut workers := []HrwWorkerNode{cap: keys.len}
		for k in keys {
			inst := st.instances[k]
			items << '{"id":${jstr(inst.id)},"model":${jstr(inst.model_name)},"state":${jstr(inst.state)},"vram_mb":${inst.vram_mb},"created_at":${inst.created_at}}'
			if inst.state == 'running' {
				workers << HrwWorkerNode{
					worker_id:       inst.id
					worker_hash:     xxh3_64_mix(u64(inst.created_at))
					ready_gpu_slots: 1
				}
			}
		}
		st.mu.unlock()
		mut pref_inst := ''
		if workers.len > 0 {
			if best := pick_hrw_worker(workers, h.namespace_hash) {
				pref_inst = best.worker_id
			}
		}
		return json_resp(.ok, '{"instances":[${items.join(',')}],"count":${items.len},"preferred_instance":${jstr(pref_inst)}}')
	}
	if req.method == .post {
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		id := (m['id'] or { json2.Any('inst_${time.now().unix_milli()}') }).str().trim_space()
		if !is_safe_asset_id(id) {
			return err_resp(.bad_request, 'Invalid instance id', 'invalid_instance_id')
		}
		mdl := (m['model'] or { json2.Any(h.cfg_store.snapshot().served_name) }).str().trim_space()
		vram := if vv := m['vram_mb'] { vv.int() } else { 4096 }
		entry := ModelInstanceEntry{
			id:         id
			model_name: mdl
			state:      'running'
			vram_mb:    vram
			created_at: time.now().unix()
		}
		st.mu.@lock()
		if id !in st.instances && st.instances.len >= p3_max_instances {
			st.mu.unlock()
			return err_resp(.too_many_requests, 'instance registry capacity reached (${p3_max_instances})', 'capacity_exceeded')
		}
		st.instances[id] = entry
		st.mu.unlock()
		return json_resp(.ok, '{"ok":true,"id":${jstr(id)},"model":${jstr(mdl)},"state":"running","vram_mb":${vram}}')
	}
	if req.method == .delete {
		if instance_id.len == 0 {
			return err_resp(.bad_request, 'Instance id required for DELETE', 'missing_instance_id')
		}
		st.mu.@lock()
		existed := instance_id in st.instances
		st.instances.delete(instance_id)
		st.mu.unlock()
		if !existed {
			return err_resp(.not_found, 'Instance not found', 'instance_not_found')
		}
		return json_resp(.ok, '{"ok":true,"deleted":${jstr(instance_id)}}')
	}
	return err_resp(.method_not_allowed, 'Method not allowed on /api/v1/instances', 'method_not_allowed')
}

fn (mut h Handler) handle_p3_hf_and_download(req http.Request, path string) http.Response {
	mut st := p3_compat_state()
	if path == '/api/hf/search' || path == '/api/hf/models' {
		if req.method != .get && req.method != .post {
			return err_resp(.method_not_allowed, 'GET or POST required', 'method_not_allowed')
		}
		if req.method == .post && req.data.trim_space().len > 0 {
			_ = decode_json_object(req.data) or {
				return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
		}
		cfg := h.cfg_store.snapshot()
		return json_resp(.ok, '{"models":[{"repo_id":${jstr(cfg.served_name)},"local":true,"format":"safetensors"}]}')
	}
	if path == '/api/download' {
		if req.method == .get {
			st.mu.@lock()
			mut jobs := []string{}
			mut keys := st.downloads.keys()
			keys.sort()
			for k in keys {
				j := st.downloads[k]
				jobs << '{"id":${jstr(j.id)},"repo_id":${jstr(j.repo_id)},"revision":${jstr(j.revision)},"status":${jstr(j.status)},"progress":${j.progress:.2f}}'
			}
			st.mu.unlock()
			return json_resp(.ok, '{"downloads":[${jobs.join(',')}]}')
		}
		if req.method == .post {
			m := decode_json_object(req.data) or {
				return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			repo_id := (m['repo_id'] or { json2.Any('') }).str().trim_space()
			validate_hf_repo_id(repo_id) or {
				return err_resp(.bad_request, err.msg(), 'invalid_repo_id')
			}
			rev := (m['revision'] or { json2.Any('main') }).str().trim_space()
			jid := 'dl_${sha256.hexhash('${repo_id}|${rev}|${time.now().unix_nano()}')[..12]}'
			job := HfDownloadJob{
				id:         jid
				repo_id:    repo_id
				revision:   if rev.len > 0 { rev } else { 'main' }
				status:     'queued'
				progress:   0.0
				created_at: time.now().unix()
			}
			st.mu.@lock()
			if jid !in st.downloads && st.downloads.len >= p3_max_downloads {
				st.mu.unlock()
				return err_resp(.too_many_requests, 'download queue capacity reached (${p3_max_downloads})', 'capacity_exceeded')
			}
			st.downloads[jid] = job
			st.mu.unlock()
			return json_resp(.ok, '{"ok":true,"id":${jstr(jid)},"repo_id":${jstr(repo_id)},"revision":${jstr(job.revision)},"status":"queued"}')
		}
		return err_resp(.method_not_allowed, 'GET or POST required on /api/download', 'method_not_allowed')
	}
	return err_resp(.not_found, 'Unknown HF route ${path}', 'not_found')
}

// ---- D1-22 & D2-12 Handlers: Audio ASR/TTS, Diffusion Image Gen/Edit, /doc/extract ----

fn (mut h Handler) handle_p3_audio_transcriptions(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/audio/transcriptions', 'method_not_allowed')
	}
	max_upload := multimodal.audio_max_upload_bytes()
	// Size rejection MUST come before backend configuration/validation so an oversized
	// body can never trigger backend work or be reported as an invalid_audio 400.
	if req.data.len > max_upload * 2 + 64 * 1024 {
		return err_resp(.request_entity_too_large, 'Audio payload exceeds size limit', 'payload_too_large')
	}
	mut wav_bytes := []u8{}
	mut lang := 'en'
	mut include_mel := false
	if m := decode_json_object(req.data) {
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
					return err_resp(.request_entity_too_large, 'Audio payload exceeds size limit', 'payload_too_large')
				}
				return err_resp(.bad_request, 'Invalid audio_base64 payload', 'invalid_audio_base64')
			}
		}
	} else if req.data.len >= 44 && req.data[0..4] == 'RIFF' {
		if req.data.len > max_upload {
			return err_resp(.request_entity_too_large, 'Audio payload exceeds size limit', 'payload_too_large')
		}
		wav_bytes = req.data.bytes()
	}
	if wav_bytes.len == 0 {
		return err_resp(.bad_request, 'Provide audio_base64 JSON or raw RIFF/WAVE payload', 'missing_audio')
	}
	if wav_bytes.len > max_upload {
		return err_resp(.request_entity_too_large, 'Audio payload exceeds size limit', 'payload_too_large')
	}
	configured := multimodal.configure_asr_backend_from_env() or {
		return err_resp(.bad_request, 'Audio transcription backend is unavailable', 'invalid_audio')
	}
	if !configured {
		return err_resp(.bad_request, 'Audio transcription backend is unavailable', 'invalid_audio')
	}
	res := if include_mel {
		multimodal.transcribe_audio_wav_with_options(wav_bytes, lang, true) or {
			return err_resp(.bad_request, 'Audio transcription request failed', 'invalid_audio')
		}
	} else {
		multimodal.transcribe_audio_wav(wav_bytes, lang) or {
			return err_resp(.bad_request, 'Audio transcription request failed', 'invalid_audio')
		}
	}
	return json_resp(.ok, '{"text":${jstr(res.text)},"language":${jstr(res.language)},"duration":${res.duration_sec:.3f},"sample_rate":${res.sample_rate},"voiced_frames":${res.voiced_frames},"total_frames":${res.total_frames},"include_mel":${include_mel},"mel_frames":${res.mel_frames},"mel_rms":${res.mel_rms:.6f}}')
}

fn (mut h Handler) handle_p3_audio_speech(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/audio/speech', 'method_not_allowed')
	}
	// Reject oversized bodies before backend configuration/validation.
	if req.data.len > 1024 * 1024 {
		return err_resp(.request_entity_too_large, 'TTS request body exceeds size limit', 'payload_too_large')
	}
	configured := multimodal.configure_tts_backend_from_env() or {
		return err_resp(.bad_request, 'TTS backend is unavailable', 'tts_error')
	}
	if !configured {
		return err_resp(.bad_request, 'TTS backend is unavailable', 'tts_error')
	}
	m := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	inp := (m['input'] or { json2.Any('') }).str()
	voice := (m['voice'] or { json2.Any('lfm3') }).str()
	speed := if sv := m['speed'] { sv.f64() } else { 1.0 }
	sr := if srv := m['sample_rate'] { srv.int() } else { 16000 }
	wav := multimodal.synthesize_tts_lfm3_wav(inp, voice, sr, speed) or {
		return err_resp(.bad_request, 'TTS synthesis request failed', 'tts_error')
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

fn (mut h Handler) handle_p3_images(req http.Request, path string) http.Response {
	mut st := p3_compat_state()
	if path.starts_with('/v1/images/files/') {
		if req.method != .get {
			return err_resp(.method_not_allowed, 'GET required on /v1/images/files/*', 'method_not_allowed')
		}
		img_id := path.all_after('/v1/images/files/').trim_space()
		if !is_safe_asset_id(img_id) {
			return err_resp(.bad_request, 'Invalid image file id', 'invalid_image_id')
		}
		st.mu.@lock()
		data := st.image_files[img_id] or { []u8{} }
		st.mu.unlock()
		if data.len == 0 {
			return err_resp(.not_found, 'Image not found', 'image_not_found')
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
		return err_resp(.method_not_allowed, 'POST required on ${path}', 'method_not_allowed')
	}
	return err_resp(.service_unavailable, 'Image diffusion backend is not loaded', 'image_engine_unavailable')
}

fn (mut h Handler) handle_p3_doc_extract(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /doc/extract', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	fname := (m['filename'] or { json2.Any('doc.txt') }).str()
	mime := (m['mime'] or { json2.Any('') }).str()
	b64 := (m['content_base64'] or { json2.Any('') }).str()
	raw := if b64.len > 0 {
		decode_base64_strict_capped(b64, 16 * 1024 * 1024) or {
			return err_resp(.bad_request, err.msg(), 'invalid_doc_base64')
		}
	} else {
		(m['content'] or { json2.Any('') }).str().bytes()
	}
	res := multimodal.extract_document(fname, mime, raw, multimodal.DocExtractLimits{}) or {
		return err_resp(.bad_request, err.msg(), 'doc_extract_rejected')
	}
	mut sc_strs := []string{}
	for p in res.scanned_pages {
		sc_strs << '${p}'
	}
	mut w_strs := []string{}
	for w in res.warnings {
		w_strs << jstr(w)
	}
	return json_resp(.ok, '{"doc_type":${jstr(res.doc_type)},"text":${jstr(res.text)},"page_count":${res.page_count},"scanned_pages":[${sc_strs.join(',')}],"needs_ocr":${res.needs_ocr},"warnings":[${w_strs.join(',')}]}')
}

// ---- D1-23 Handlers: Outbound MCP Client Hub + /tool-media/ ----

fn (mut h Handler) handle_p3_mcp_hub(req http.Request, path string) http.Response {
	mut st := p3_compat_state()
	if path == '/v1/mcp/hub/servers' {
		if req.method == .get {
			st.mu.@lock()
			mut arr := []string{}
			mut ks := st.mcp_servers.keys()
			ks.sort()
			for k in ks {
				sv := st.mcp_servers[k]
				arr << '{"name":${jstr(sv.name)},"transport":${jstr(sv.transport)},"endpoint":${jstr(sv.endpoint)},"auto_restart":${sv.auto_restart},"restart_count":${sv.restart_count},"max_restarts":${sv.max_restarts},"healthy":${sv.healthy}}'
			}
			st.mu.unlock()
			return json_resp(.ok, '{"servers":[${arr.join(',')}],"count":${arr.len}}')
		}
		if req.method == .post {
			m := decode_json_object(req.data) or {
				return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			name := (m['name'] or { json2.Any('') }).str().trim_space()
			if !is_safe_asset_id(name) {
				return err_resp(.bad_request, 'Invalid MCP server name', 'invalid_mcp_name')
			}
			transport := (m['transport'] or { json2.Any('stdio') }).str().trim_space().to_lower()
			if transport !in ['stdio', 'streamable_http'] {
				return err_resp(.bad_request, 'transport must be stdio or streamable_http', 'invalid_transport')
			}
			endpoint := (m['endpoint'] or { json2.Any('') }).str().trim_space()
			if endpoint.len == 0 {
				return err_resp(.bad_request, 'endpoint is required', 'missing_endpoint')
			}
			if transport == 'streamable_http' {
				validate_fetch_url(endpoint, h.cfg_store.snapshot().web_fetch_allowed_nets) or {
					return err_resp(.bad_request, 'Invalid MCP HTTP endpoint: ${err}', 'ssrf_refused')
				}
			} else if transport == 'stdio' {
				validate_mcp_stdio_endpoint(endpoint) or {
					return err_resp(.forbidden, 'Invalid MCP stdio endpoint: ${err}', 'stdio_forbidden')
				}
			}
			max_r := if mr := m['max_restarts'] { mr.int() } else { 5 }
			srv := McpUpstreamServer{
				name:         name
				transport:    transport
				endpoint:     endpoint
				auto_restart: if ar := m['auto_restart'] { ar.bool() } else { true }
				max_restarts: if max_r > 0 { max_r } else { 5 }
				healthy:      true
			}
			st.mu.@lock()
			if name !in st.mcp_servers && st.mcp_servers.len >= p3_max_mcp_servers {
				st.mu.unlock()
				return err_resp(.too_many_requests, 'MCP hub server capacity reached (${p3_max_mcp_servers})', 'capacity_exceeded')
			}
			st.mcp_servers[name] = srv
			st.mu.unlock()
			return json_resp(.ok, '{"ok":true,"name":${jstr(name)},"transport":${jstr(transport)},"healthy":true}')
		}
		return err_resp(.method_not_allowed, 'GET or POST required on /v1/mcp/hub/servers', 'method_not_allowed')
	}
	if path == '/v1/mcp/hub/restart' {
		if req.method != .post {
			return err_resp(.method_not_allowed, 'POST required on /v1/mcp/hub/restart', 'method_not_allowed')
		}
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		name := (m['name'] or { json2.Any('') }).str().trim_space()
		st.mu.@lock()
		if mut sv := st.mcp_servers[name] {
			if !sv.auto_restart || sv.restart_count >= sv.max_restarts {
				sv.healthy = false
				st.mcp_servers[name] = sv
				rc := sv.restart_count
				mr := sv.max_restarts
				st.mu.unlock()
				return err_resp(.service_unavailable, 'MCP server ${name} exceeded max_restarts (${rc}/${mr})', 'mcp_circuit_open')
			}
			sv.restart_count++
			sv.healthy = true
			st.mcp_servers[name] = sv
			rc := sv.restart_count
			st.mu.unlock()
			return json_resp(.ok, '{"ok":true,"name":${jstr(name)},"restart_count":${rc},"healthy":true}')
		}
		st.mu.unlock()
		return err_resp(.not_found, 'MCP server not found', 'mcp_server_not_found')
	}
	if path.starts_with('/tool-media/') {
		media_id := path.all_after('/tool-media/').trim_space()
		if !is_safe_asset_id(media_id) {
			return err_resp(.bad_request, 'Invalid tool-media id', 'invalid_media_id')
		}
		if req.method == .post {
			max_item_bytes := 4 * 1024 * 1024
			max_total_bytes := 64 * 1024 * 1024
			if req.data.len > max_item_bytes {
				return err_resp(.request_entity_too_large, 'tool-media payload exceeds ${max_item_bytes} bytes', 'payload_too_large')
			}
			st.mu.@lock()
			if media_id !in st.tool_media && st.tool_media.len >= p3_max_tool_media {
				st.mu.unlock()
				return err_resp(.too_many_requests, 'tool-media store capacity reached (${p3_max_tool_media})', 'capacity_exceeded')
			}
			mut total_bytes := i64(req.data.len)
			for tk, tv in st.tool_media {
				if tk != media_id {
					total_bytes += i64(tv.len)
				}
			}
			if total_bytes > i64(max_total_bytes) {
				st.mu.unlock()
				return err_resp(.request_entity_too_large, 'tool-media aggregate memory budget (64 MiB) exceeded', 'capacity_exceeded')
			}
			st.tool_media[media_id] = req.data.bytes()
			st.mu.unlock()
			return json_resp(.ok, '{"ok":true,"id":${jstr(media_id)},"bytes":${req.data.len}}')
		}
		if req.method == .get {
			st.mu.@lock()
			data := st.tool_media[media_id] or { []u8{} }
			st.mu.unlock()
			if data.len == 0 {
				return err_resp(.not_found, 'tool-media asset not found', 'not_found')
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
		return err_resp(.method_not_allowed, 'GET or POST required on /tool-media/*', 'method_not_allowed')
	}
	return err_resp(.not_found, 'Unknown MCP hub route ${path}', 'not_found')
}

// ---- D1-24 Handlers: engine-ext-v1 Extensions & Harness Proxy ----

fn (mut h Handler) handle_p3_extensions_and_proxy(req http.Request, path string) http.Response {
	mut st := p3_compat_state()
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
					sps << jstr(sp)
				}
				arr << '{"id":${jstr(e.id)},"api_version":${jstr(e.api_version)},"service_points":[${sps.join(',')}],"enabled":${e.enabled}}'
			}
			st.mu.unlock()
			return json_resp(.ok, '{"extensions":[${arr.join(',')}],"count":${arr.len}}')
		}
		if req.method == .post {
			m := decode_json_object(req.data) or {
				return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			id := (m['id'] or { json2.Any('') }).str().trim_space()
			if !is_safe_asset_id(id) {
				return err_resp(.bad_request, 'Invalid extension id', 'invalid_extension_id')
			}
			ver := (m['api_version'] or { json2.Any('engine-ext-v1') }).str().trim_space()
			if ver != 'engine-ext-v1' {
				return err_resp(.bad_request, 'Unsupported extension api_version: ${ver}', 'unsupported_ext_version')
			}
			mut sps := []string{}
			if spa := m['service_points'] {
				if spa !is []json2.Any {
					return err_resp(.bad_request, 'service_points must be an array', 'invalid_service_point')
				}
				for item in spa.as_array() {
					sp := item.str().trim_space().to_upper()
					if sp !in ['SP1', 'SP2', 'SP3', 'SP4'] {
						return err_resp(.bad_request, 'Invalid service point ${sp} (expected SP1..SP4)', 'invalid_service_point')
					}
					sps << sp
				}
			}
			if sps.len == 0 {
				sps = ['SP1']
			}
			st.mu.@lock()
			if id !in st.extensions && st.extensions.len >= p3_max_extensions {
				st.mu.unlock()
				return err_resp(.too_many_requests, 'extension registry capacity reached (${p3_max_extensions})', 'capacity_exceeded')
			}
			st.extensions[id] = EngineExtensionEntry{
				id:             id
				api_version:    ver
				service_points: sps
				enabled:        true
			}
			st.mu.unlock()
			return json_resp(.ok, '{"ok":true,"id":${jstr(id)},"api_version":"engine-ext-v1","service_points_count":${sps.len}}')
		}
		return err_resp(.method_not_allowed, 'GET or POST required on /v1/extensions', 'method_not_allowed')
	}
	if path == '/v1/proxy/route' {
		if req.method != .post {
			return err_resp(.method_not_allowed, 'POST required on /v1/proxy/route', 'method_not_allowed')
		}
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		mdl := (m['model'] or { json2.Any(h.cfg_store.snapshot().served_name) }).str()
		har := (m['harness'] or { json2.Any('') }).str()
		local_ok := if lh := m['local_healthy'] { lh.bool() } else { true }
		dec := resolve_harness_route(mdl, har, local_ok)
		return json_resp(.ok, '{"harness":${jstr(dec.harness)},"mode":${jstr(dec.mode)},"base_model":${jstr(dec.base_model)},"target_backend":${jstr(dec.target_backend)},"retry_hollow":${dec.retry_hollow},"quorum_required":${dec.quorum_required}}')
	}
	if path == '/v1/proxy/learn-400' {
		if req.method != .post {
			return err_resp(.method_not_allowed, 'POST required on /v1/proxy/learn-400', 'method_not_allowed')
		}
		m := decode_json_object(req.data) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		param := (m['param'] or { json2.Any('') }).str().trim_space()
		err_msg := (m['error_body'] or { json2.Any('') }).str()
		if param.len > 128 || err_msg.len > 16384 {
			return err_resp(.bad_request, 'learn-400 param or error_body exceeds size cap', 'payload_too_large')
		}
		vals := learn_400_enum_values(err_msg)
		if param.len == 0 || vals.len == 0 {
			return err_resp(.bad_request, 'No enum values learned from error_body', 'no_enum_learned')
		}
		if vals.len > 64 {
			return err_resp(.bad_request, 'Too many learned enum values (max 64)', 'too_many_values')
		}
		st.mu.@lock()
		if param !in st.learned_400_map && st.learned_400_map.len >= p3_max_learned_400 {
			st.mu.unlock()
			return err_resp(.too_many_requests, 'learned 400 map capacity reached (${p3_max_learned_400})', 'capacity_exceeded')
		}
		st.learned_400_map[param] = vals.clone()
		st.mu.unlock()
		mut vs := []string{}
		for v in vals {
			vs << jstr(v)
		}
		return json_resp(.ok, '{"ok":true,"param":${jstr(param)},"learned_values":[${vs.join(',')}]}')
	}
	return err_resp(.not_found, 'Unknown extension/proxy route ${path}', 'not_found')
}

// ---- D1-25 Handlers: Request History, Settings, Debug, OpenAPI, Laya/Narrator/Shadow ----

fn (mut h Handler) handle_p3_observability(req http.Request, path string, query map[string]string) http.Response {
	mut st := p3_compat_state()
	match path {
		'/api/requests' {
			if req.method != .get {
				return err_resp(.method_not_allowed, 'GET required on /api/requests', 'method_not_allowed')
			}
			st.mu.@lock()
			recs := st.request_history.clone()
			st.mu.unlock()
			mut arr := []string{cap: recs.len}
			for r in recs {
				arr << '{"id":${jstr(r.id)},"method":${jstr(r.method)},"path":${jstr(r.path)},"status_code":${r.status_code},"latency_ms":${r.latency_ms:.3f},"timestamp_ms":${r.timestamp_ms}}'
			}
			return json_resp(.ok, '{"requests":[${arr.join(',')}],"count":${arr.len}}')
		}
		'/settings', '/config' {
			if req.method == .post {
				m := decode_json_object(req.data) or {
					return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
				// Validate all keys, value sizes, and total capacity BEFORE mutating (transactional).
				mut pending := map[string]string{}
				for k, v in m {
					kt := k.trim_space()
					if kt.len == 0 {
						continue
					}
					if kt.len > 128 {
						return err_resp(.bad_request, 'settings key exceeds 128 byte limit', 'invalid_setting_key')
					}
					vs := v.str()
					if vs.len > 4096 {
						return err_resp(.bad_request, 'settings value for ${kt} exceeds 4096 byte limit', 'setting_value_too_large')
					}
					pending[kt] = vs
				}
				st.mu.@lock()
				mut new_keys := 0
				for kt, _ in pending {
					if kt !in st.settings {
						new_keys++
					}
				}
				if st.settings.len + new_keys > p3_max_settings {
					st.mu.unlock()
					return err_resp(.too_many_requests, 'settings store capacity reached (${p3_max_settings})', 'capacity_exceeded')
				}
				for kt, vs in pending {
					st.settings[kt] = vs
				}
				cnt := st.settings.len
				st.mu.unlock()
				return json_resp(.ok, '{"ok":true,"updated_count":${cnt}}')
			}
			if req.method != .get {
				return err_resp(.method_not_allowed, 'GET or POST required on ${path}', 'method_not_allowed')
			}
			st.mu.@lock()
			mut pairs := []string{}
			mut ks := st.settings.keys()
			ks.sort()
			for k in ks {
				pairs << '${jstr(k)}:${jstr(st.settings[k])}'
			}
			st.mu.unlock()
			return json_resp(.ok, '{"settings":{${pairs.join(',')}}}')
		}
		'/debug/profile' {
			if req.method != .get && req.method != .head {
				return err_resp(.method_not_allowed, 'GET or HEAD required on /debug/profile', 'method_not_allowed')
			}
			want_counters := (query['counters'] or { '0' }) == '1'
			cfg := h.cfg_store.snapshot()
			h.metrics.mu.@lock()
			reqs := h.metrics.requests_total
			ptoks := h.metrics.prompt_tokens_total
			ctoks := h.metrics.completion_tokens_total
			h.metrics.mu.unlock()
			counters_json := if want_counters {
				',"counters":{"requests_total":${reqs},"prompt_tokens_total":${ptoks},"completion_tokens_total":${ctoks}}'
			} else {
				''
			}
			return json_resp(.ok, '{"profile_stages":${cfg.profile_stages},"epoch":${cfg.epoch}${counters_json}}')
		}
		'/debug/ecu' {
			if req.method != .get && req.method != .head {
				return err_resp(.method_not_allowed, 'GET or HEAD required on /debug/ecu', 'method_not_allowed')
			}
			cfg := h.cfg_store.snapshot()
			return json_resp(.ok, '{"power_mode":${jstr(cfg.power_mode)},"ecu_active":${h.ecu != unsafe { nil }}}')
		}
		'/debug/kernel-coverage/reset' {
			if req.method != .post {
				return err_resp(.method_not_allowed, 'POST required on /debug/kernel-coverage/reset', 'method_not_allowed')
			}
			if req.data.trim_space().len > 0 {
				_ = decode_json_object(req.data) or {
					return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
			}
			if h.kernel_watchdog != unsafe { nil } {
				h.kernel_watchdog.reset()
			}
			st.mu.@lock()
			st.kernel_cov_resets++
			rc := st.kernel_cov_resets
			st.mu.unlock()
			return json_resp(.ok, '{"ok":true,"reset_count":${rc}}')
		}
		'/debug/traces/recent' {
			if req.method != .get && req.method != .head {
				return err_resp(.method_not_allowed, 'GET or HEAD required on /debug/traces/recent', 'method_not_allowed')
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
			recs := st.request_history.clone()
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
				arr << '{"seq":${r.seq},"trace_id":${jstr(r.id)},"path":${jstr(r.path)},"status":${r.status_code},"latency_ms":${r.latency_ms:.3f}}'
				if r.seq > next_cursor {
					next_cursor = r.seq
				}
			}
			return json_resp(.ok, '{"traces":[${arr.join(',')}],"count":${arr.len},"next_cursor":${next_cursor}}')
		}
		'/openapi.json' {
			if req.method != .get && req.method != .head {
				return err_resp(.method_not_allowed, 'GET or HEAD required on /openapi.json', 'method_not_allowed')
			}
			return json_resp(.ok, '{"openapi":"3.1.0","info":{"title":"Engine-Synthesis-V API","version":"1.0.0"},"paths":{"/v1/chat/completions":{"post":{}},"/v1/completions":{"post":{}},"/v1/messages":{"post":{}},"/v1/responses":{"post":{}},"/v1/audio/transcriptions":{"post":{}},"/v1/audio/speech":{"post":{}},"/v1/images/generations":{"post":{}},"/v1/images/edits":{"post":{}},"/doc/extract":{"post":{}},"/v1/vram":{"get":{},"post":{}},"/v1/supervisor/status":{"get":{}},"/metrics":{"get":{}}}}')
		}
		'/v1/laya/control', '/v1/narrator/control', '/v1/shadow/control' {
			if req.method == .post {
				m := decode_json_object(req.data) or {
					return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
				st.mu.@lock()
				if path == '/v1/laya/control' {
					if ev := m['enabled'] {
						st.control_modes.laya_enabled = ev.bool()
					}
					if pv := m['profile'] {
						st.control_modes.laya_profile = pv.str()
					}
				} else if path == '/v1/narrator/control' {
					if ev := m['enabled'] {
						st.control_modes.narrator_enabled = ev.bool()
					}
					if vv := m['voice'] {
						st.control_modes.narrator_voice = vv.str()
					}
				} else {
					if ev := m['enabled'] {
						st.control_modes.shadow_enabled = ev.bool()
					}
					if sv := m['sample_pct'] {
						sp := sv.f64()
						if math.is_nan(sp) || math.is_inf(sp, 0) || sp < 0.0 || sp > 100.0 {
							st.mu.unlock()
							return err_resp(.bad_request, 'sample_pct must be finite in [0.0, 100.0]', 'invalid_sample_pct')
						}
						st.control_modes.shadow_sample_pc = sp
					}
				}
				cm := st.control_modes
				st.mu.unlock()
				return json_resp(.ok, '{"ok":true,"laya":{"enabled":${cm.laya_enabled},"profile":${jstr(cm.laya_profile)}},"narrator":{"enabled":${cm.narrator_enabled},"voice":${jstr(cm.narrator_voice)}},"shadow":{"enabled":${cm.shadow_enabled},"sample_pct":${cm.shadow_sample_pc:.2f}}}')
			}
			st.mu.@lock()
			cm := st.control_modes
			st.mu.unlock()
			return json_resp(.ok, '{"laya":{"enabled":${cm.laya_enabled},"profile":${jstr(cm.laya_profile)}},"narrator":{"enabled":${cm.narrator_enabled},"voice":${jstr(cm.narrator_voice)}},"shadow":{"enabled":${cm.shadow_enabled},"sample_pct":${cm.shadow_sample_pc:.2f}}}')
		}
		else {
			return err_resp(.not_found, 'Unknown observability route ${path}', 'not_found')
		}
	}
}

// ---- D1-26 Handlers: Supervisor Watchdog Pause / Resume / Restart ----

fn (mut h Handler) handle_p3_supervisor(req http.Request, path string) http.Response {
	mut st := p3_compat_state()
	match path {
		'/v1/supervisor/status' {
			if req.method != .get && req.method != .head {
				return err_resp(.method_not_allowed, 'GET or HEAD required on /v1/supervisor/status', 'method_not_allowed')
			}
			st.mu.@lock()
			sv := st.supervisor
			st.mu.unlock()
			return json_resp(.ok, '{"keep_engine":${sv.keep_engine},"paused":${sv.paused},"restarting":${sv.restarting},"restart_count":${sv.restart_count},"pause_reason":${jstr(sv.pause_reason)},"retry_after_s":${sv.retry_after_s}}')
		}
		'/v1/supervisor/pause' {
			if req.method != .post {
				return err_resp(.method_not_allowed, 'POST required', 'method_not_allowed')
			}
			mut reason := 'maintenance_pause'
			if req.data.trim_space().len > 0 {
				m := decode_json_object(req.data) or {
					return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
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
			return json_resp(.ok, '{"ok":true,"paused":true,"reason":${jstr(reason)}}')
		}
		'/v1/supervisor/resume' {
			if req.method != .post {
				return err_resp(.method_not_allowed, 'POST required', 'method_not_allowed')
			}
			if req.data.trim_space().len > 0 {
				_ = decode_json_object(req.data) or {
					return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
			}
			st.mu.@lock()
			st.supervisor.paused = false
			st.supervisor.restarting = false
			st.supervisor.pause_reason = ''
			st.mu.unlock()
			return json_resp(.ok, '{"ok":true,"paused":false,"restarting":false}')
		}
		'/v1/supervisor/restart' {
			if req.method != .post {
				return err_resp(.method_not_allowed, 'POST required', 'method_not_allowed')
			}
			return err_resp_status(501, 'Self-restart is not wired to supervisor process manager; use systemd restart or /v1/supervisor/pause', 'unsupported_operation')
		}
		else {
			return err_resp(.not_found, 'Unknown supervisor route ${path}', 'not_found')
		}
	}
}

// Central compatibility route dispatcher wired into Handler.handle_route.
pub fn (mut h Handler) try_handle_p3_route(req http.Request, path string, query map[string]string) ?http.Response {
	match path {
		'/load' { return h.handle_p3_load(req) }
		'/unload' { return h.handle_p3_unload(req) }
		'/sleep/checkpoint' { return h.handle_p3_deep_sleep_ckpt(req, false) }
		'/wake/checkpoint' { return h.handle_p3_deep_sleep_ckpt(req, true) }
		'/v1/vram' { return h.handle_p3_vram(req) }
		'/api/v1/instances' { return h.handle_p3_instances(req, '') }
		'/api/hf/search', '/api/hf/models', '/api/download' {
			return h.handle_p3_hf_and_download(req, path)
		}
		'/v1/audio/transcriptions' { return h.handle_p3_audio_transcriptions(req) }
		'/v1/audio/speech' { return h.handle_p3_audio_speech(req) }
		'/v1/images/generations', '/v1/images/edits' { return h.handle_p3_images(req, path) }
		'/doc/extract' { return h.handle_p3_doc_extract(req) }
		'/v1/mcp/hub/servers', '/v1/mcp/hub/restart' { return h.handle_p3_mcp_hub(req, path) }
		'/v1/extensions', '/v1/proxy/route', '/v1/proxy/learn-400' {
			return h.handle_p3_extensions_and_proxy(req, path)
		}
		'/api/requests', '/settings', '/config', '/debug/profile', '/debug/ecu',
		'/debug/kernel-coverage/reset',
		'/debug/traces/recent', '/openapi.json', '/v1/laya/control', '/v1/narrator/control',
		'/v1/shadow/control' {
			return h.handle_p3_observability(req, path, query)
		}
		'/v1/supervisor/status', '/v1/supervisor/pause', '/v1/supervisor/resume',
		'/v1/supervisor/restart' {
			return h.handle_p3_supervisor(req, path)
		}
		else {
			if path.starts_with('/api/v1/instances/') {
				return h.handle_p3_instances(req, path.all_after('/api/v1/instances/'))
			}
			if path.starts_with('/v1/images/files/') {
				return h.handle_p3_images(req, path)
			}
			if path.starts_with('/tool-media/') {
				return h.handle_p3_mcp_hub(req, path)
			}
			if resp := h.try_handle_runtime_integration_route(req, path, query) {
				return resp
			}
			return none
		}
	}
}
