module server

import config
import cuda
import kv
import model
import net
import os
import scheduler
import storage
import strings
import sync
import sync.stdatomic
import time
import tokenizer

// Double-buffered immutable snapshot of scheduler / page-table / disk telemetry.
// Readers (/health, /metrics, /v1/telemetry, /admin/benchmark) read the active slot
// lock-free without calling run_barrier or racing on scheduler.jobs.
pub struct ActiveSlotTelemetry {
pub:
	job_id           int
	phase            string
	seq_len          int
	prompt_left      int
	generated_tokens int
	gdn_slot         int
	pages            int
}

pub struct TelemetrySnapshot {
pub:
	seq              u64
	sched_m          scheduler.SchedulerMetrics
	rider_prom       string
	used_pages       int
	total_pages      int
	ram_pages        int
	disk_pages       int
	disk_bytes       u64
	eager_fallback   bool
	mtp_desync_skips u64
	stage_breakdown  model.StageBreakdown
	active_slots     []ActiveSlotTelemetry
}

@[heap]
pub struct TelemetrySnapshotBus {
mut:
	mu       sync.Mutex
	active   u64
	slots    [2]TelemetrySnapshot
	has_data bool
}

pub fn new_telemetry_snapshot_bus() &TelemetrySnapshotBus {
	return &TelemetrySnapshotBus{}
}

pub fn (mut b TelemetrySnapshotBus) publish(snap &TelemetrySnapshot) {
	b.mu.@lock()
	next_idx := int((stdatomic.load_u64(&b.active) + 1) & 1)
	b.slots[next_idx] = *snap
	stdatomic.store_u64(&b.active, u64(next_idx))
	b.has_data = true
	b.mu.unlock()
}

pub fn (b &TelemetrySnapshotBus) read() ?TelemetrySnapshot {
	if !b.has_data {
		return none
	}
	idx := int(stdatomic.load_u64(&b.active) & 1)
	return b.slots[idx]
}

fn publish_telemetry_snapshot_from_state(mut bus TelemetrySnapshotBus, sched_m &scheduler.SchedulerMetrics, used_pages int, total_pages int, ram_pages int, disk_pages int, disk_bytes u64, rider_prom string, eager_fb bool, mtp_desync u64, sb &model.StageBreakdown, slots []ActiveSlotTelemetry) {
	if bus == unsafe { nil } {
		return
	}
	bus.publish(&TelemetrySnapshot{
		sched_m:          *sched_m
		rider_prom:       rider_prom
		used_pages:       used_pages
		total_pages:      total_pages
		ram_pages:        ram_pages
		disk_pages:       disk_pages
		disk_bytes:       disk_bytes
		eager_fallback:   eager_fb
		mtp_desync_skips: mtp_desync
		stage_breakdown:  *sb
		active_slots:     slots
	})
}

fn (mut h Handler) refresh_telemetry_snapshot_from_state(sched_m &scheduler.SchedulerMetrics, used_pages int, total_pages int, ram_pages int, disk_pages int, disk_bytes u64, rider_prom string, eager_fb bool, mtp_desync u64, sb &model.StageBreakdown, slots []ActiveSlotTelemetry) {
	publish_telemetry_snapshot_from_state(mut h.tel_bus, sched_m, used_pages, total_pages,
		ram_pages, disk_pages, disk_bytes, rider_prom, eager_fb, mtp_desync, sb, slots)
}

fn collect_telemetry_snapshot_from_refs(sched &scheduler.Scheduler, pt &kv.PageTable, disk &storage.DiskTier, mdl &model.Qwen4ExpModel, cfg_store &config.ConfigStore) TelemetrySnapshot {
	mut up := 0
	mut tp := 0
	mut rp := 0
	mut dp := 0
	if pt != unsafe { nil } {
		tp = pt.pages.len
		for p in pt.pages {
			if p.state != .free_page {
				up++
			}
		}
		rp = pt.ram_pages.len
		dp = pt.disk_prefix_pages_count()
	}
	db := if disk != unsafe { nil } { disk.stats().used_bytes } else { u64(0) }
	mut sm := scheduler.SchedulerMetrics{}
	mut r_prom := ''
	mut eager_fb := false
	mut slots := []ActiveSlotTelemetry{}
	if sched != unsafe { nil } {
		sm = sched.metrics()
		r_prom = sched.export_prometheus()
		eager_fb = sched.recovery.is_eager_fallback()
		slots = []ActiveSlotTelemetry{cap: sched.jobs.len}
		for j in sched.jobs {
			phase := if j.prompt_left > 0 {
				'prefill'
			} else if j.is_generating {
				'decode'
			} else {
				'active'
			}
			slots << ActiveSlotTelemetry{
				job_id:           j.id
				phase:            phase
				seq_len:          j.seq_len
				prompt_left:      j.prompt_left
				generated_tokens: j.generated_tokens
				gdn_slot:         j.gdn_slot
				pages:            j.page_ids.len
			}
		}
	}
	mtp_skips := if mdl != unsafe { nil } && mdl.active_arch.family == .nemochonk {
		mdl.nc.mtp_desync_skips
	} else {
		u64(0)
	}
	sb := if mdl != unsafe { nil } {
		mdl.stage_breakdown()
	} else if cfg_store != unsafe { nil } && cfg_store.snapshot().profile_stages {
		model.StageBreakdown{
			enabled: true
		}
	} else {
		model.StageBreakdown{}
	}
	return TelemetrySnapshot{
		sched_m:          sm
		rider_prom:       r_prom
		used_pages:       up
		total_pages:      tp
		ram_pages:        rp
		disk_pages:       dp
		disk_bytes:       db
		eager_fallback:   eager_fb
		mtp_desync_skips: mtp_skips
		stage_breakdown:  sb
		active_slots:     slots
	}
}

fn refresh_telemetry_bus_from_refs(mut bus TelemetrySnapshotBus, sched &scheduler.Scheduler, pt &kv.PageTable, disk &storage.DiskTier, mdl &model.Qwen4ExpModel, cfg_store &config.ConfigStore) {
	if bus == unsafe { nil } {
		return
	}
	snap := collect_telemetry_snapshot_from_refs(sched, pt, disk, mdl, cfg_store)
	publish_telemetry_snapshot_from_state(mut bus, &snap.sched_m, snap.used_pages, snap.total_pages,
		snap.ram_pages, snap.disk_pages, snap.disk_bytes, snap.rider_prom, snap.eager_fallback,
		snap.mtp_desync_skips, &snap.stage_breakdown, snap.active_slots)
}

fn (mut h Handler) snapshot_telemetry_unlocked() TelemetrySnapshot {
	return collect_telemetry_snapshot_from_refs(h.sched, h.pt, h.disk, h.opts.model, h.cfg_store)
}

pub fn (mut h Handler) refresh_telemetry_snapshot() {
	if h.tel_bus == unsafe { nil } {
		return
	}
	h.mu.@lock()
	snap := h.snapshot_telemetry_unlocked()
	h.mu.unlock()
	h.refresh_telemetry_snapshot_from_state(&snap.sched_m, snap.used_pages, snap.total_pages,
		snap.ram_pages, snap.disk_pages, snap.disk_bytes, snap.rider_prom, snap.eager_fallback,
		snap.mtp_desync_skips, &snap.stage_breakdown, snap.active_slots)
}

pub fn (mut h Handler) get_telemetry_snapshot() TelemetrySnapshot {
	if h.tel_bus != unsafe { nil } {
		if snap := h.tel_bus.read() {
			return snap
		}
	}
	h.mu.@lock()
	snap := h.snapshot_telemetry_unlocked()
	h.mu.unlock()
	h.refresh_telemetry_snapshot_from_state(&snap.sched_m, snap.used_pages, snap.total_pages,
		snap.ram_pages, snap.disk_pages, snap.disk_bytes, snap.rider_prom, snap.eager_fallback,
		snap.mtp_desync_skips, &snap.stage_breakdown, snap.active_slots)
	return snap
}

const host_rss_default_high_water_bytes = u64(8) * 1024 * 1024 * 1024
const host_rss_watchdog_min_interval_ms = u64(15_000)

fn host_rss_high_water_bytes(host_ram_limit_mb int) u64 {
	if host_ram_limit_mb > 0 {
		lim_bytes := u64(host_ram_limit_mb) * 1024 * 1024
		return (lim_bytes * 3) / 4
	}
	return host_rss_default_high_water_bytes
}

// check_host_rss_watchdog_at checks process VmRSS when idle (never blocking an active decode
// step), evicts server caches and runs Boehm GC unmap if RSS exceeds the high-water threshold.
fn (mut h Handler) check_host_rss_watchdog_at(now_ms u64, rss_override u64) bool {
	if h.metrics != unsafe { nil } {
		h.metrics.mu.@lock()
		active := h.metrics.active_jobs
		h.metrics.mu.unlock()
		if active > 0 {
			return false
		}
	}
	prev_ms := stdatomic.load_u64(&h.last_rss_watchdog_ms)
	if prev_ms > 0 && now_ms >= prev_ms && now_ms - prev_ms < host_rss_watchdog_min_interval_ms {
		return false
	}
	if !stdatomic.compare_and_swap_u64(&h.last_rss_watchdog_ms, prev_ms, now_ms) {
		return false
	}
	rss := if rss_override > 0 { rss_override } else { cuda.read_process_rss_bytes() }
	if rss == 0 {
		return false
	}
	cfg := h.cfg_store.snapshot()
	threshold := host_rss_high_water_bytes(cfg.host_ram_limit_mb)
	if rss <= threshold {
		return false
	}
	mut http_cache := unsafe { global_http_fetch_cache }
	http_evicted := http_cache.evict_for_pressure()
	resp_evicted := if h.resp_store != unsafe { nil } { h.resp_store.evict_expired() } else { 0 }
	mut search_evicted := 0
	h.tool_ctx_mu.@lock()
	if h.tool_ctx != unsafe { nil } && h.tool_ctx.search_cache != unsafe { nil } {
		search_evicted = h.tool_ctx.search_cache.evict_for_pressure()
	}
	h.tool_ctx_mu.unlock()
	mut p3_st := p3_compat_state()
	p3_evicted := p3_st.evict_caches_for_pressure()
	rss_after := cuda.trigger_host_gc_unmap()
	eprintln('[engine-synthesis] WARN host_rss_watchdog: rss_before_bytes=${rss} rss_after_bytes=${rss_after} threshold_bytes=${threshold} evicted_http=${http_evicted} evicted_search=${search_evicted} evicted_resp=${resp_evicted} evicted_p3=${p3_evicted}')
	return true
}

fn (mut h Handler) check_host_rss_watchdog() bool {
	return h.check_host_rss_watchdog_at(u64(time.sys_mono_now() / 1_000_000), 0)
}

fn (mut h Handler) notify_active_jobs_drained() {
	select {
		h.drain_ch <- true {
		}
		else {
		}
	}
	_ = h.check_host_rss_watchdog()
}

// prometheus_escape_label escapes backslash, double-quote, and newline per Prometheus text format.
pub fn prometheus_escape_label(s string) string {
	if !s.contains('\\') && !s.contains('"') && !s.contains('\n') {
		return s
	}
	mut sb := strings.new_builder(s.len + 8)
	for b in s.bytes() {
		match b {
			`\\` { sb.write_string('\\\\') }
			`"` { sb.write_string('\\"') }
			`\n` { sb.write_string('\\n') }
			else { sb.write_u8(b) }
		}
	}
	return sb.str()
}

// read_csprng_bytes reads cryptographically secure random bytes from /dev/urandom,
// failing fast if unavailable instead of falling back to predictable PRNG state.
pub fn read_csprng_bytes(n int) []u8 {
	if n <= 0 {
		return []u8{}
	}
	mut f := os.open('/dev/urandom') or {
		panic('fatal: cannot open /dev/urandom for cryptographic secret: ${err}')
	}
	defer {
		f.close()
	}
	mut buf := []u8{len: n}
	mut off := 0
	for off < n {
		got := f.read(mut buf[off..]) or {
			panic('fatal: /dev/urandom read failed for cryptographic secret: ${err}')
		}
		if got <= 0 {
			panic('fatal: unexpected EOF reading /dev/urandom for cryptographic secret')
		}
		off += got
	}
	return buf
}

pub fn (mut h Handler) close_resources() {
	if h.owner != unsafe { nil } {
		h.owner.stop()
		h.owner = unsafe { nil }
	}
	if h.cancel_pipe != unsafe { nil } {
		h.cancel_pipe.close()
	}
	if h.draft_windows != unsafe { nil } {
		h.draft_windows.close()
		h.draft_windows = unsafe { nil }
	}
	if h.eg2_engine != unsafe { nil } {
		h.eg2_engine.free_gpu()
		h.eg2_engine = unsafe { nil }
	}
	if h.nvml_probe != unsafe { nil } {
		h.nvml_probe.close()
	}
	rate_limit_reset()
}

pub fn start_server_with_opts(mut cfg_store config.ConfigStore, mut pt kv.PageTable, opts ServerOptions) ! {
	cfg := cfg_store.snapshot()
	mut handler := new_handler(mut cfg_store, mut pt, opts)
	mut handler_ptr := &handler
	bind_addr := '${opts.host}:${cfg.port}'
	mut listener := if opts.host == '0.0.0.0' || opts.host == '::' || opts.host == '' {
		net.listen_tcp(.ip6, '[::]:${cfg.port}', dualstack: true) or {
			net.listen_tcp(.ip, '0.0.0.0:${cfg.port}')!
		}
	} else if opts.host.contains(':') {
		net.listen_tcp(.ip6, '[${opts.host}]:${cfg.port}', dualstack: true)!
	} else {
		net.listen_tcp(.ip, bind_addr)!
	}
	defer {
		listener.close() or {}
		handler_ptr.close_resources()
	}
	listener.set_accept_timeout(1 * time.second)
	max_http_conns := 512
	conn_ch := chan &net.TcpConn{cap: max_http_conns}
	for _ in 0 .. 64 {
		spawn fn [mut handler_ptr, conn_ch] () {
			for {
				mut c := <-conn_ch or { break }
				c.set_read_timeout(15 * time.second)
				serve_tcp_conn(mut handler_ptr, mut c)
			}
		}()
	}
	mut accept_errs := 0
	println('[engine-synthesis] HTTP server listening on ${bind_addr} (served=${cfg.served_name}, cache_mode=${opts.cache_mode}, auth=${opts.api_key.len > 0}, chunked_sse=true)')
	for {
		mut conn := listener.accept() or {
			if err.code() == net.err_timed_out_code {
				accept_errs = 0
				_ = handler_ptr.check_host_rss_watchdog()
				continue
			}
			accept_errs++
			if accept_errs <= 5 || accept_errs % 100 == 0 {
				eprintln('[engine-synthesis] accept() failed (${accept_errs}): ${err}')
			}
			if accept_errs >= 1000 {
				break
			}
			continue
		}
		accept_errs = 0
		mut queued := false
		select {
			conn_ch <- conn {
				queued = true
			}
			else {
				queued = false
			}
		}
		if !queued {
			_ = conn.write_string('HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 43\r\nConnection: close\r\n\r\n{"error":"server connection limit reached"}') or {
				eprintln('[server] warning: 503 connection-limit write failed: ${err}')
				0
			}
			conn.close() or {}
			continue
		}
	}
	conn_ch.close()
}

pub fn start_server(mut cfg_store config.ConfigStore, mut pt kv.PageTable) ! {
	start_server_with_opts(mut cfg_store, mut pt, ServerOptions{})!
}

// quantize_dflash_draft_limit maps raw_limit into {0, 1, 3, 5, 7, 11, 14} so verify
// rows = limit + 1 stays in {2, 4, 6, 8, 12, 15}. Values 8..9 snap down to 7
// (cur_rows=8) to avoid crossing the cur_rows > 8 fast-path cliff into cur_rows=12,
// while raw_limit >= 10 still quantizes up to 11/14.
pub fn quantize_dflash_draft_limit(raw_limit int) int {
	if raw_limit >= 14 {
		return 14
	} else if raw_limit <= 0 {
		return 0
	} else if raw_limit <= 1 {
		return 1
	} else if raw_limit <= 3 {
		return 3
	} else if raw_limit <= 5 {
		return 5
	} else if raw_limit <= 9 {
		return 7
	} else if raw_limit <= 11 {
		return 11
	}
	return 14
}

// sched_owner_mode_from_env — R-3 §7.2 toggle reader.
// unset | '' | 'continuous'      -> .continuous (default batched mixed-row forward, §I4)
// '0' | 'off' | 'false'          -> .off        (handler-driven path)
// '1' | 'on' | 'true' | 'serial' -> .serial     (owner thread, one forward per active row)
// Anything else returns .off so a typo can never silently change engine behaviour.
fn sched_owner_mode_from_env() scheduler.SchedMode {
	env := os.getenv('ESV_SCHED_OWNER').trim_space().to_lower()
	match env {
		'0', 'off', 'false' {
			return .off
		}
		'1', 'on', 'true', 'serial' {
			return .serial
		}
		'', 'continuous' {
			return .continuous
		}
		else {
			return .off
		}
	}
}

fn resolve_stop_tokens_from_tok_and_eos(tok_opt ?&tokenizer.BpeTokenizer, model_eos_id int) []u32 {
	mut stops := []u32{}
	if tok := tok_opt {
		for name in ['<|endoftext|>', '<|im_end|>', '</s>'] {
			if id := tok.added_tokens[name] {
				if id !in stops {
					stops << id
				}
			} else if id := tok.vocab[name] {
				if id !in stops {
					stops << id
				}
			}
		}
	}
	if model_eos_id > 0 && u32(model_eos_id) !in stops {
		stops << u32(model_eos_id)
	}
	if stops.len == 0 {
		stops = [u32(151643), u32(151645)]
	}
	return stops
}

fn resolve_stop_tokens_from_tok(tok_opt ?&tokenizer.BpeTokenizer) []u32 {
	return resolve_stop_tokens_from_tok_and_eos(tok_opt, -1)
}
