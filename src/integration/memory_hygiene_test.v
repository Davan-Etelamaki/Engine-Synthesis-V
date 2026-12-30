// Scope: Unit tests for bounded server caches, ring-buffered request history, and host RSS watchdog.
// Targets: PartitionedDnsCache, EphemeralRunOwnerRegistry, P3CompatState LRU caps & request_history ring,
//          Handler.slot_saves cap, LiveTraceCollector auto-drain, and check_host_rss_watchdog_at.
// Invariants: All server caches remain strictly bounded across 1,000+ inserts, zero per-request
//             request_history cloning, and RSS watchdog skips active decode steps while evicting caches when idle.
module integration

import config
import contracts
import kv.core
import model.adapters
import model.qwen4
import net.http
import os
import scheduler.infra as sched_infra
import server.admin
import server.http as srv_http
import server.infra
import server.security
import server.web_tools
import storage
import sync
import sys.telemetry
import time

fn mem_test_handler(limit_mb int) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:       'mem-hygiene-test'
		max_seq_len:       4096
		chunk_size:        1024
		shared_chunk_size: 512
		page_size:         256
		host_ram_limit_mb: limit_mb
	})
	mut pt := core.new_page_table(16, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		dry_run: true
	})
	return cs, h
}

fn test_partitioned_dns_cache_bounded_and_deduplicated() {
	mut cache := web_tools.PartitionedDnsCache{
		ttl_ms: 60_000
	}
	resolver := fn (host string) ![]string {
		return ['198.51.100.1']
	}
	for i in 0 .. 1500 {
		host := 'host-${i}.example.org'
		ips := cache.resolve(host, resolver) or { panic('resolve failed: ${err}') }
		assert ips == ['198.51.100.1']
	}
	mut total := 0
	for s_idx in 0 .. web_tools.dns_cache_shards {
		cache.shards[s_idx].mu.@lock()
		shard_n := cache.shards[s_idx].entries.len
		assert shard_n <= web_tools.dns_cache_max_entries_per_shard, 'shard ${s_idx} exceeded cap: ${shard_n}'
		for _, bucket in cache.shards[s_idx].buckets {
			mut seen := map[string]bool{}
			for k in bucket {
				assert k !in seen, 'duplicate key ${k} in DNS expiry bucket'
				seen[k] = true
			}
		}
		total += shard_n
		cache.shards[s_idx].mu.unlock()
	}
	assert total > 0 && total <= web_tools.dns_cache_shards * web_tools.dns_cache_max_entries_per_shard
}

fn test_ephemeral_run_owner_registry_delete_ttl_and_cap() {
	mut reg := security.EphemeralRunOwnerRegistry{
		owners: map[string]security.EphemeralRunOwnerEntry{}
		order:  []string{}
	}
	base_ns := i64(1_000_000_000_000)

	// Claim and verify delete removes owner immediately.
	o1, claimed1 := reg.claim_owner_at('run-del', 'tenant-a', 60, base_ns)
	assert o1 == 'tenant-a' && claimed1
	assert reg.get_owner_at('run-del', base_ns + 1000) == 'tenant-a'
	reg.delete_owner('run-del')
	assert reg.get_owner_at('run-del', base_ns + 2000) == ''
	assert 'run-del' !in reg.owners

	// Verify TTL expiry removes owner on lookup.
	o2, claimed2 := reg.claim_owner_at('run-ttl', 'tenant-b', 10, base_ns)
	assert o2 == 'tenant-b' && claimed2
	assert reg.get_owner_at('run-ttl', base_ns + 11 * 1_000_000_000) == ''
	assert 'run-ttl' !in reg.owners

	// Verify hard cap <= 2048 across 2,500 inserts.
	for i in 0 .. 2500 {
		rid := 'run-${i}'
		_, _ = reg.claim_owner_at(rid, 'tenant-${i % 7}', 300, base_ns + i64(i))
	}
	assert reg.owners.len <= security.ephemeral_owner_max_entries
	assert reg.owners.len == security.ephemeral_owner_max_entries
	assert 'run-0' !in reg.owners
	assert 'run-2499' in reg.owners
}

fn test_p3_compat_state_bounded_lru_and_request_history_ring() {
	mut st := admin.P3CompatState{
		instances:       map[string]admin.ModelInstanceEntry{}
		downloads:       map[string]admin.HfDownloadJob{}
		image_files:     map[string][]u8{}
		mcp_servers:     map[string]admin.McpUpstreamServer{}
		tool_media:      map[string][]u8{}
		extensions:      map[string]admin.EngineExtensionEntry{}
		learned_400_map: map[string][]string{}
		settings:        map[string]string{}
	}
	// 1. request_history ring buffer stays strictly <= 256 with exact newest-256 ordering.
	for i in 0 .. 1050 {
		st.record_live_request('GET', '/req/${i}', 200, 1.5)
	}
	st.mu.@lock()
	hist := st.snapshot_request_history_locked()
	st.mu.unlock()
	assert hist.len == admin.p3_request_history_cap
	assert hist[0].path == '/req/${1050 - admin.p3_request_history_cap}'
	assert hist[hist.len - 1].path == '/req/1049'
	assert hist[0].seq == u64(1050 - admin.p3_request_history_cap + 1)
	assert hist[hist.len - 1].seq == u64(1050)

	// 2. image_files capped at <= 64 entries and <= 32 MiB (LRU eviction).
	st.mu.@lock()
	payload := []u8{len: 1024, init: u8(0x5a)}
	for i in 0 .. 1000 {
		id := 'img_${i}'
		st.image_files[id] = payload
		admin.p3_lru_touch(mut st.image_files_order, id)
		st.enforce_caps_locked()
	}
	assert st.image_files.len == admin.p3_max_image_files
	assert st.image_files_bytes <= admin.p3_max_image_files_bytes
	assert 'img_0' !in st.image_files
	assert 'img_999' in st.image_files

	// Byte-budget eviction: 40 entries x 1 MiB > 32 MiB must evict down to <= 32 MiB.
	big_1m := []u8{len: 1024 * 1024, init: u8(0xab)}
	for i in 0 .. 40 {
		id := 'big_${i}'
		st.image_files[id] = big_1m
		admin.p3_lru_touch(mut st.image_files_order, id)
		st.enforce_caps_locked()
	}
	assert st.image_files_bytes <= admin.p3_max_image_files_bytes
	assert st.image_files.len <= 32

	// 3. instances capped at <= 64.
	for i in 0 .. 1000 {
		id := 'inst_${i}'
		st.instances[id] = admin.ModelInstanceEntry{
			id:         id
			model_name: 'm'
			state:      'running'
		}
		admin.p3_lru_touch(mut st.instances_order, id)
		st.enforce_caps_locked()
	}
	assert st.instances.len == admin.p3_max_instances
	assert 'inst_0' !in st.instances
	assert 'inst_999' in st.instances

	// 4. downloads capped at <= 128.
	for i in 0 .. 1000 {
		id := 'dl_${i}'
		st.downloads[id] = admin.HfDownloadJob{
			id:      id
			repo_id: 'org/repo'
		}
		admin.p3_lru_touch(mut st.downloads_order, id)
		st.enforce_caps_locked()
	}
	assert st.downloads.len == admin.p3_max_downloads
	assert 'dl_0' !in st.downloads
	assert 'dl_999' in st.downloads

	// 5. learned_400_map capped at <= 512.
	for i in 0 .. 1000 {
		id := 'k_${i}'
		st.learned_400_map[id] = ['a', 'b']
		admin.p3_lru_touch(mut st.learned_400_order, id)
		st.enforce_caps_locked()
	}
	assert st.learned_400_map.len == admin.p3_max_learned_400
	assert 'k_0' !in st.learned_400_map
	assert 'k_999' in st.learned_400_map
	st.mu.unlock()
}

fn test_handler_slot_saves_bounded() {
	_, mut h := mem_test_handler(0)
	defer { h.close_resources() }
	h.mu.@lock()
	for i in 0 .. 1000 {
		meta := admin.encode_slot_save_meta(admin.SlotSaveMeta{
			snapshot_id: 0
			filename:    'slot_${i}.json'
			num_toks:    i
		})
		_ = h.admin_st.record_slot_save_locked(i, meta)
	}
	assert h.admin_st.slot_saves.len == admin.max_slot_saves
	assert 0 !in h.admin_st.slot_saves
	assert 999 in h.admin_st.slot_saves
	h.mu.unlock()
}

fn test_live_trace_auto_drain_and_disabled_skip() {
	mut c := infra.new_live_trace_collector_with_caps(32, 2, 4)
	for i in 0 .. 1000 {
		assert c.record_hit_at('route', 'GET /health', i64(1_000_000 + i))
	}
	snap := c.snapshot_activity_at('all', 60_000, 1_002_000)
	assert snap.total_hits == 1000
	assert snap.dropped_events == 0

	// Disabled spans_enabled == 0 skips recording without error.
	c.spans_enabled = 0
	assert !c.record_hit_at('route', 'GET /disabled', 1_003_000)
	snap2 := c.snapshot_activity_at('all', 60_000, 1_003_000)
	assert snap2.total_hits == 1000
}

fn test_host_rss_watchdog_and_health_rss_field() {
	_, mut h := mem_test_handler(1024) // 75% threshold = 768 MiB
	defer { h.close_resources() }
	assert srv_http.host_rss_high_water_bytes(1024) == u64(768) * 1024 * 1024
	assert srv_http.host_rss_high_water_bytes(0) == srv_http.host_rss_default_high_water_bytes

	// Populate server caches so watchdog eviction is verifiable.
	mut hc := h.web_tools_st.http_fetch_cache
	hc.put(&web_tools.HttpCacheEntry{
		url:       'https://watchdog-test.example/item'
		body:      'cached-body'
		byte_size: 64
		protected: false
	})
	h.infra_st.resp_store.put(&infra.StoredResponse{
		id:         'resp-expired-wd'
		created_at: time.now().unix() - infra.resp_store_default_ttl_sec - 10
		model:      'test'
		status:     'completed'
		stored:     true
	})

	// Must NOT trigger while active_jobs > 0 (never block active decode).
	h.metrics.mu.@lock()
	h.metrics.active_jobs = 1
	h.metrics.mu.unlock()
	assert !h.check_host_rss_watchdog_at(100_000, u64(2) * 1024 * 1024 * 1024)
	assert hc.get('https://watchdog-test.example/item') != none

	// When idle and RSS > threshold, triggers GC unmap and evicts caches.
	h.metrics.mu.@lock()
	h.metrics.active_jobs = 0
	h.metrics.mu.unlock()
	assert h.check_host_rss_watchdog_at(100_000, u64(2) * 1024 * 1024 * 1024)
	assert hc.get('https://watchdog-test.example/item') == none
	assert 'resp-expired-wd' !in h.infra_st.resp_store.entries

	// /health exposes hardware.process_rss_bytes > 0 and GC/cgroup fields.
	resp := h.handle(http.Request{
		method: .get
		url:    '/health'
	})
	assert resp.status_code == 200
	obj := infra.decode_json_object(resp.body) or { panic('invalid /health JSON: ${err}') }
	hw := (obj['hardware'] or { panic('missing hardware in /health') }).as_map()
	rss_val := (hw['process_rss_bytes'] or { panic('missing process_rss_bytes in /health') }).i64()
	assert rss_val > 0
	assert 'gc_heap_bytes' in hw
	assert 'gc_free_bytes' in hw
	assert 'gc_unmapped_bytes' in hw
	assert 'cgroup_high_bytes' in hw
	assert 'cgroup_max_bytes' in hw
}

fn test_host_rss_high_water_bytes_with_cgroup() {
	mib := u64(1024 * 1024)
	assert srv_http.host_rss_high_water_bytes_with_cgroup(1024, 512 * mib, 2048 * mib) == 384 * mib
	assert srv_http.host_rss_high_water_bytes_with_cgroup(2048, 0, 1024 * mib) == 768 * mib
	assert srv_http.host_rss_high_water_bytes_with_cgroup(512, 1024 * mib, 2048 * mib) == 384 * mib
	assert srv_http.host_rss_high_water_bytes_with_cgroup(0, 0, 0) == srv_http.host_rss_default_high_water_bytes
	max_u := ~u64(0)
	assert srv_http.host_rss_high_water_bytes_with_cgroup(0, max_u, 0) == (max_u / 4) * 3 + ((max_u % 4) * 3) / 4
}

fn test_host_rss_watchdog_hysteresis_and_loop_stop() {
	_, mut h := mem_test_handler(1024) // 75% threshold = 768 MiB
	defer { h.close_resources() }
	mut hc := h.web_tools_st.http_fetch_cache
	gib := u64(1024 * 1024 * 1024)
	assert h.check_host_rss_watchdog_at(100_000, 2 * gib)

	// Flat baseline above threshold (+256 MiB < +512 MiB step) must NOT re-trigger GC.
	h.last_rss_post_gc_bytes = 2 * gib
	hc.put(&web_tools.HttpCacheEntry{
		url:       'https://watchdog-hyst.example/keep'
		body:      'cached'
		byte_size: 32
		protected: false
	})
	assert !h.check_host_rss_watchdog_at(120_000, 2 * gib + 256 * 1024 * 1024)
	assert hc.get('https://watchdog-hyst.example/keep') != none

	// Crossing +512 MiB post-GC growth must re-trigger GC and evict caches.
	assert h.check_host_rss_watchdog_at(140_000, 2 * gib + 512 * 1024 * 1024)
	assert hc.get('https://watchdog-hyst.example/keep') == none

	// Recheck interval (300s) re-triggers even with flat RSS above threshold.
	h.last_rss_post_gc_bytes = 3 * gib
	assert h.check_host_rss_watchdog_at(140_000 + srv_http.host_rss_gc_recheck_interval_ms, 3 * gib)

	// Singleflight guard blocks overlapping watchdog runs without touching caches.
	h.rss_watchdog_inflight = 1
	hc.put(&web_tools.HttpCacheEntry{
		url:       'https://watchdog-sf.example/keep'
		body:      'cached'
		byte_size: 32
		protected: false
	})
	assert !h.check_host_rss_watchdog_at(140_000 + srv_http.host_rss_gc_recheck_interval_ms + 20_000, 3 * gib)
	assert hc.get('https://watchdog-sf.example/keep') != none
	h.rss_watchdog_inflight = 0

	// Watchdog loop processes non-blocking rss_wake_ch wake and stops cleanly via stop_ch/done_ch.
	stop_ch := chan bool{cap: 1}
	done_ch := chan bool{cap: 1}
	mut h_ptr := &h
	spawn h_ptr.start_host_rss_watchdog_loop(stop_ch, done_ch)
	select {
		h.rss_wake_ch <- true {
		}
		else {
			assert false, 'rss_wake_ch must accept non-blocking wake signal'
		}
	}
	stop_ch <- true
	mut stopped := false
	select {
		_ := <-done_ch {
			stopped = true
		}
		time.Duration(2 * time.second) {
			stopped = false
		}
	}
	assert stopped, 'host RSS watchdog loop did not stop cleanly'
	assert h.rss_watchdog_inflight == 0
}

fn test_no_llm_backend_returns_503_and_embed_only_ready_200() {
	mut cs_none := config.new_config_store(config.RuntimeConfig{
		served_name: 'img-only-test'
		max_seq_len: 4096
		page_size:   256
	})
	mut pt_none := core.new_page_table(16, 256, true, true)
	mut h_none := srv_http.new_handler(mut cs_none, mut pt_none, srv_http.ServerOptions{})
	defer { h_none.close_resources() }
	for ep in ['/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/responses/compact',
		'/v1/messages', '/v1/prewarm'] {
		r := h_none.handle(http.Request{
			method: .post
			url:    ep
			data:   '{"model":"img-only-test","messages":[{"role":"user","content":"hi"}],"prompt":"hi","input":"hi"}'
		})
		assert r.status_code == 503, 'expected 503 for ${ep}, got ${r.status_code}'
	}
	assert h_none.sched.metrics().faulted_jobs == 0
	r_health := h_none.handle(http.Request{
		method: .get
		url:    '/health'
	})
	assert r_health.status_code == 200
	h_obj := infra.decode_json_object(r_health.body) or { panic('invalid /health JSON: ${err}') }
	caps := (h_obj['capabilities'] or { panic('missing capabilities') }).as_array().map(it.str())
	for llm_cap in ['chat_completions', 'completions', 'responses', 'anthropic_messages'] {
		assert llm_cap !in caps, 'unexpected capability ${llm_cap} without LLM backend'
	}
	r_get := h_none.handle(http.Request{
		method: .get
		url:    '/v1/chat/completions'
	})
	assert r_get.status_code == 405

	mut cs_eg2 := config.new_config_store(config.RuntimeConfig{
		served_name: 'eg2-test'
		model_dir:   '/nonexistent/eg2-ready-test'
		max_seq_len: 4096
		page_size:   256
	})
	mut pt_eg2 := core.new_page_table(1, 256, false, false)
	mut h_eg2 := srv_http.new_handler(mut cs_eg2, mut pt_eg2, srv_http.ServerOptions{
		embed_only:  true
		load_eg2_fn: fn (_ string, _ string) !contracts.EmbeddingEnginePort {
			return error('unused')
		}
	})
	defer { h_eg2.close_resources() }
	r_ready := h_eg2.handle(http.Request{
		method: .get
		url:    '/ready'
	})
	assert r_ready.status_code == 200
	r_chat := h_eg2.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		data:   '{"model":"eg2-test","messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_chat.status_code == 503
	assert h_eg2.sched.metrics().faulted_jobs == 0
}

fn test_sanitize_monitor_headers_empty_fast_path() {
	empty := map[string]string{}
	out := telemetry.sanitize_monitor_headers(empty)
	assert out.len == 0
	redacted := telemetry.sanitize_monitor_headers({
		'Authorization': 'Bearer tok'
		'Accept':        'application/json'
	})
	assert redacted['Authorization'] == '[REDACTED]'
	assert redacted['Accept'] == 'application/json'
}

fn test_draft_window_cross_slot_prefix_lru_and_pressure_evict() {
	mut pool := sched_infra.new_gdn_draft_window_pool(5, 4, 2, 2, 2)!
	mut rt := sched_infra.DraftWindowRuntime{
		mu:               sync.new_mutex()
		pool:             pool
		enabled:          true
		snapshots:        map[int]sched_infra.DraftWindowSnapshot{}
		prefix_snapshots: map[string]sched_infra.DraftWindowSnapshot{}
		prefix_lru_order: []string{}
		prefix_lru_cap:   sched_infra.draft_window_prefix_lru_cap
		windows:          map[int][]f32{}
	}
	for pos in 0 .. 4 {
		rt.pool.write_tap(0, i64(pos), [f32(pos + 1), f32(pos + 2)])!
	}
	prompt := [u32(10), u32(11), u32(12), u32(13)]
	assert rt.capture_for_slot(0, prompt, 2)

	// Pre-populate slot 2 with an unrelated snapshot so we verify cross-slot restore replaces it.
	for pos in 0 .. 4 {
		rt.pool.write_tap(2, i64(pos), [f32(50 + pos), f32(60 + pos)])!
	}
	old_slot2 := [u32(40), u32(41), u32(42), u32(43)]
	assert rt.capture_for_slot(2, old_slot2, 2)
	old_slot2_hash := rt.snapshots[2].prefix_hash

	// Cross-slot restore on slot 2 reuses bounded prefix LRU and replaces stale slot snapshot.
	hit := rt.restore_for_prefix_detailed(2, 4, prompt, 2)
	assert hit.ok && hit.from_prefix && hit.reason == .none
	assert rt.pool.read_window(2, i64(0), 4)! == [f32(1), 2, 2, 3, 3, 4, 4, 5]
	assert rt.snapshots[2].prefix_hash != old_slot2_hash
	assert rt.snapshots[2].prefix_hash == rt.snapshots[0].prefix_hash

	// Capturing a 65-page prompt inserts only its terminal valid page-rounded prefix
	// and must not evict prior conversation entries from the 64-entry LRU.
	for pos in 0 .. 130 {
		rt.pool.write_tap(1, i64(pos), [f32(pos), f32(pos + 1)])!
	}
	long_65p := []u32{len: 130, init: u32(5000 + index)}
	assert rt.capture_for_slot(1, long_65p, 2)
	prior_still_hit := rt.restore_for_prefix_detailed(3, 4, prompt, 2)
	assert prior_still_hit.ok && prior_still_hit.from_prefix

	// Expected cold misses increment cold_misses instead of restore_failures.
	miss_slot := rt.restore_for_prefix_detailed(4, 4, [u32(99), 98, 97, 96], 2)
	assert !miss_slot.ok && miss_slot.reason == .missing_snapshot && miss_slot.reason.is_expected_cold_miss()
	miss_prefix := rt.restore_for_prefix_detailed(3, 4, [u32(99), 98, 97, 96], 2)
	assert !miss_prefix.ok && miss_prefix.reason == .missing_page_prefix && miss_prefix.reason.is_expected_cold_miss()
	assert rt.cold_misses == 2 && rt.restore_failures == 0

	// Bounded LRU cap stays <= 64 across 70 distinct prompts.
	for i in 0 .. 70 {
		p := [u32(1000 + i), u32(2000 + i)]
		rt.pool.write_tap(0, 0, [f32(i), f32(i + 1)])!
		rt.pool.write_tap(0, 1, [f32(i + 2), f32(i + 3)])!
		assert rt.capture_for_slot(0, p, 2)
	}
	assert rt.prefix_snapshots.len == sched_infra.draft_window_prefix_lru_cap
	assert rt.prefix_lru_order.len == sched_infra.draft_window_prefix_lru_cap
	evicted := rt.evict_idle_for_pressure()
	assert evicted > 0
	assert rt.enabled
	assert rt.prefix_snapshots.len == 0
	assert rt.windows.len == 0
	assert rt.pool.resident_slots == 0
}

fn test_p3_compat_write_path_enforces_all_caps_without_get() {
	_, mut h := mem_test_handler(0)
	defer { h.close_resources() }
	mut st := admin.p3_compat_state(mut h.admin_st)
	st.mu.@lock()
	st.image_files.clear()
	st.image_files_order = []string{}
	st.image_files_bytes = 0
	st.instances.clear()
	st.instances_order = []string{}
	st.downloads.clear()
	st.downloads_order = []string{}
	st.learned_400_map.clear()
	st.learned_400_order = []string{}
	st.tool_media.clear()
	for i in 0 .. admin.p3_max_image_files + 10 {
		st.image_files['wp_img_${i}'] = []u8{len: 64, init: 1}
	}
	for i in 0 .. admin.p3_max_instances + 10 {
		id := 'wp_inst_${i}'
		st.instances[id] = admin.ModelInstanceEntry{
			id:         id
			model_name: 'm'
			state:      'running'
		}
	}
	for i in 0 .. admin.p3_max_downloads + 10 {
		id := 'wp_dl_${i}'
		st.downloads[id] = admin.HfDownloadJob{
			id:      id
			repo_id: 'org/repo'
		}
	}
	for i in 0 .. admin.p3_max_learned_400 + 10 {
		st.learned_400_map['wp_k_${i}'] = ['a']
	}
	st.mu.unlock()

	// Insert via POST /tool-media/ past p3_max_tool_media with zero GET calls.
	mut rejected := false
	for i in 0 .. admin.p3_max_tool_media + 5 {
		resp := h.admin_st.handle_p3_mcp_hub(http.Request{
			method: .post
			url:    '/tool-media/wp_tm_${i}'
			data:   'x'
		}, '/tool-media/wp_tm_${i}')
		if i == 0 {
			assert resp.status_code == 200
		}
		if resp.status_code == 429 {
			rejected = true
		}
	}
	assert rejected, 'tool_media POST must enforce p3_max_tool_media without any GET'

	st.mu.@lock()
	assert st.image_files.len <= admin.p3_max_image_files
	assert st.instances.len <= admin.p3_max_instances
	assert st.downloads.len <= admin.p3_max_downloads
	assert st.learned_400_map.len <= admin.p3_max_learned_400
	assert st.tool_media.len <= admin.p3_max_tool_media
	st.image_files.clear()
	st.image_files_order = []string{}
	st.image_files_bytes = 0
	st.instances.clear()
	st.instances_order = []string{}
	st.downloads.clear()
	st.downloads_order = []string{}
	st.learned_400_map.clear()
	st.learned_400_order = []string{}
	st.tool_media.clear()
	st.mu.unlock()
}

fn test_probe_volume_multi_iteration_sanity() {
	tmp := os.join_path(os.temp_dir(), 'es_probe_vol_${os.getpid()}')
	os.mkdir_all(tmp) or { panic('mkdir_all failed: ${err}') }
	defer {
		os.rmdir_all(tmp) or {}
	}
	t0 := time.sys_mono_now()
	res := storage.probe_volume(tmp)
	elapsed_ms := (time.sys_mono_now() - t0) / 1_000_000
	assert res.probe_bytes == 256 * 1024
	assert res.write_bw_mb_s > 0.0
	assert res.read_bw_mb_s > 0.0
	assert res.write_lat_us > 0.0
	assert res.read_lat_us > 0.0
	assert res.recommended_queue_depth >= 2 && res.recommended_queue_depth <= 8
	assert elapsed_ms < 5000
	leftovers := os.ls(tmp) or { panic(err) }
	assert leftovers.len == 0
}

fn test_draft_window_compact_snapshot_large_ring_and_byte_budget() {
	hidden_dim := 64
	draft_window := 3
	page_size := 256
	chunk_size := 16384
	mut pool := sched_infra.new_gdn_draft_window_pool(4, draft_window, page_size, chunk_size,
		hidden_dim)!
	assert pool.ring_rows == 16387
	mut rt := sched_infra.DraftWindowRuntime{
		mu:               sync.new_mutex()
		pool:             pool
		enabled:          true
		snapshots:        map[int]sched_infra.DraftWindowSnapshot{}
		prefix_snapshots: map[string]sched_infra.DraftWindowSnapshot{}
		prefix_lru_order: []string{}
		prefix_lru_cap:   sched_infra.draft_window_prefix_lru_cap
		windows:          map[int][]f32{}
	}
	mut expected := []f32{len: draft_window * hidden_dim}
	for pos in 0 .. page_size {
		mut row := []f32{len: hidden_dim}
		for j in 0 .. hidden_dim {
			val := f32(pos * 100 + j + 1) * f32(0.25)
			row[j] = val
			if pos >= page_size - draft_window {
				expected[(pos - (page_size - draft_window)) * hidden_dim + j] = val
			}
		}
		rt.pool.write_tap(0, i64(pos), row)!
	}
	prompt_a := []u32{len: page_size, init: u32(100 + index)}
	assert rt.capture_for_slot(0, prompt_a, page_size)
	snap_a := rt.snapshots[0].snap
	assert snap_a.compact_first_pos == i64(page_size - draft_window)
	assert snap_a.data.len == draft_window * hidden_dim
	assert snap_a.data.len < rt.pool.ring_rows * hidden_dim
	assert snap_a.written_pos.len == draft_window
	assert snap_a.max_pos == i64(page_size - 1)
	assert snap_a.data == expected

	// Direct snapshot_slot_window error guards.
	if _ := rt.pool.snapshot_slot_window(-1, 1) {
		assert false, 'out-of-range slot must fail'
	}
	if _ := rt.pool.snapshot_slot_window(3, 1) {
		assert false, 'unallocated slot must fail'
	}
	if _ := rt.pool.snapshot_slot_window(0, 0) {
		assert false, 'end_excl <= 0 must fail'
	}
	if _ := rt.pool.snapshot_slot_window(0, i64(page_size + 1)) {
		assert false, 'end_excl > max_pos + 1 must fail'
	}

	// Cross-slot restore produces bitwise-identical window and reuses ring buffers in-place.
	hit := rt.restore_for_prefix_detailed(1, page_size, prompt_a, page_size)
	assert hit.ok && hit.from_prefix && hit.reason == .none
	read_back := rt.pool.read_window(1, i64(page_size - draft_window), draft_window)!
	assert read_back == expected
	data_ptr := voidptr(rt.pool.slots[1].data.data)
	wp_ptr := voidptr(rt.pool.slots[1].written_pos.data)
	hit2 := rt.restore_for_prefix_detailed(1, page_size, prompt_a, page_size)
	assert hit2.ok && hit2.reason == .none
	assert voidptr(rt.pool.slots[1].data.data) == data_ptr
	assert voidptr(rt.pool.slots[1].written_pos.data) == wp_ptr
	assert rt.pool.read_window(1, i64(page_size - draft_window), draft_window)! == expected

	// Earlier page not covered by compact terminal window returns missing_page_prefix cold miss.
	for pos in page_size .. page_size * 2 {
		mut row := []f32{len: hidden_dim}
		for j in 0 .. hidden_dim {
			row[j] = f32(pos * 10 + j)
		}
		rt.pool.write_tap(0, i64(pos), row)!
	}
	prompt_2p := []u32{len: page_size * 2, init: u32(200 + index)}
	assert rt.capture_for_slot(0, prompt_2p, page_size)
	assert rt.snapshots[0].snap.compact_first_pos == i64(page_size * 2 - draft_window)
	cold_before := rt.cold_misses
	fail_before := rt.restore_failures
	early_miss := rt.restore_for_prefix_detailed(0, page_size, prompt_2p, page_size)
	assert !early_miss.ok && early_miss.reason == .missing_page_prefix
	assert rt.cold_misses == cold_before + 1 && rt.restore_failures == fail_before

	// Byte-budget eviction caps prefix_snapshots to exactly 2 entries when budget fits 2.
	rt.prefix_snapshots.clear()
	rt.prefix_lru_order.clear()
	one_snap_bytes := u64(draft_window * hidden_dim) * 4 + u64(draft_window) * 8 + u64(1) * 16
	rt.snapshot_budget_bytes = u64(2) * one_snap_bytes
	mut prompts := [][]u32{}
	for i in 0 .. 4 {
		p := []u32{len: page_size, init: u32(10000 + i * 500 + index)}
		prompts << p
		assert rt.capture_for_slot(0, p, page_size)
	}
	assert rt.prefix_snapshots.len == 2
	assert rt.prefix_lru_order.len == 2
	m0 := rt.restore_for_prefix_detailed(2, page_size, prompts[0], page_size)
	m1 := rt.restore_for_prefix_detailed(2, page_size, prompts[1], page_size)
	assert !m0.ok && m0.reason == .missing_snapshot && m0.reason.is_expected_cold_miss()
	assert !m1.ok && m1.reason == .missing_snapshot && m1.reason.is_expected_cold_miss()
	h2 := rt.restore_for_prefix_detailed(2, page_size, prompts[2], page_size)
	h3 := rt.restore_for_prefix_detailed(2, page_size, prompts[3], page_size)
	assert h2.ok && h2.from_prefix
	assert h3.ok && h3.from_prefix

	// CPU record_hidden_tap reuses tap_bits_scratch and tap_row_scratch without growing past dim.
	mut fp16_rows := []u16{len: 2 * hidden_dim}
	for r in 0 .. 2 {
		for j in 0 .. hidden_dim {
			// Standard FP16 bit patterns for exact non-zero values (0x3c00 = 1.0, 0x4000 = 2.0, etc.).
			fp16_rows[r * hidden_dim + j] = u16(0x3c00 + ((r * 17 + j) % 8) * 0x0100)
		}
	}
	mut mdl := qwen4.Qwen4ExpModel{}
	mdl.act.hidden = unsafe { voidptr(fp16_rows.data) }
	taps_before := rt.taps
	rt.record_hidden_tap(&mdl, 0, i64(page_size * 2), 0)
	assert rt.tap_bits_scratch.len == hidden_dim
	assert rt.tap_row_scratch.len == hidden_dim
	bits_ptr := voidptr(rt.tap_bits_scratch.data)
	row_ptr := voidptr(rt.tap_row_scratch.data)
	rt.record_hidden_tap(&mdl, 0, i64(page_size * 2 + 1), 1)
	rt.record_hidden_tap(&mdl, 0, i64(page_size * 2 + 2), 0)
	assert rt.taps == taps_before + 3
	assert voidptr(rt.tap_bits_scratch.data) == bits_ptr
	assert voidptr(rt.tap_row_scratch.data) == row_ptr
	assert rt.tap_bits_scratch.len == hidden_dim
	assert rt.tap_row_scratch.len == hidden_dim
	tapped := rt.pool.read_window(0, i64(page_size * 2), 3)!
	for j in 0 .. hidden_dim {
		assert tapped[j] == adapters.f16_bits_to_f32(fp16_rows[j])
		assert tapped[hidden_dim + j] == adapters.f16_bits_to_f32(fp16_rows[hidden_dim + j])
		assert tapped[2 * hidden_dim + j] == adapters.f16_bits_to_f32(fp16_rows[j])
	}
	rt.close()
	assert rt.tap_bits_scratch.len == 0
	assert rt.tap_row_scratch.len == 0
}
