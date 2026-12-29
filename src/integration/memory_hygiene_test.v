// Scope: Unit tests for bounded server caches, ring-buffered request history, and host RSS watchdog.
// Targets: PartitionedDnsCache, EphemeralRunOwnerRegistry, P3CompatState LRU caps & request_history ring,
//          Handler.slot_saves cap, LiveTraceCollector auto-drain, and check_host_rss_watchdog_at.
// Invariants: All server caches remain strictly bounded across 1,000+ inserts, zero per-request
//             request_history cloning, and RSS watchdog skips active decode steps while evicting caches when idle.
module integration

import config
import kv.core
import net.http
import server.admin
import server.http as srv_http
import server.infra
import server.security
import server.web_tools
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

	// /health exposes hardware.process_rss_bytes > 0.
	resp := h.handle(http.Request{
		method: .get
		url:    '/health'
	})
	assert resp.status_code == 200
	obj := infra.decode_json_object(resp.body) or { panic('invalid /health JSON: ${err}') }
	hw := (obj['hardware'] or { panic('missing hardware in /health') }).as_map()
	rss_val := (hw['process_rss_bytes'] or { panic('missing process_rss_bytes in /health') }).i64()
	assert rss_val > 0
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
