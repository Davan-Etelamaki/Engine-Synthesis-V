// Scope: Persistent memory store sanitization, WAL durability, expiry cleanup, and hybrid search.
// Targets: store/retrieve, eviction/compact, TTL cleanup, list/search, and execute_memory_tool parity.
// Invariants: WAL state survives replay and expired entries are removed without affecting live records.
module storage

import os
import storage.wal_codec
import sync.stdatomic
import sys
import time
import x.json2

fn test_store_retrieve_and_sanitization() {
	mut s := new_native_memory_store('') or { panic(err) }

	// Reject invalid storage keys
	if _ := s.store(MemoryRecord{
		storage_key: ''
		content:     'bad'
	})
	{
		assert false, 'empty key should fail'
	}
	if _ := s.store(MemoryRecord{
		storage_key: '../etc/passwd'
		content:     'bad'
	})
	{
		assert false, 'traversal key should fail'
	}
	if _ := s.store(MemoryRecord{
		storage_key: '/leading/slash'
		content:     'bad'
	})
	{
		assert false, 'leading slash key should fail'
	}
	if _ := s.store(MemoryRecord{
		storage_key: 'bad\0key'
		content:     'bad'
	})
	{
		assert false, 'null byte key should fail'
	}

	// Sanitize conversation_id and store msg: prefixed key
	long_conv := 'conv/with spaces!@#' + 'a'.repeat(250)
	key := s.store(MemoryRecord{
		storage_key:     'msg:abc123'
		content:         'hello native memory'
		title:           'Greeting'
		tags:            ['greet', 'test']
		conversation_id: long_conv
		record_type:     'message'
		role:            'assistant'
		metadata:        {
			'source': 'unit'
		}
	}) or { panic(err) }
	assert key == 'msg:abc123'

	// Retrieve by exact key and by unprefixed key (msg:<key> fallback)
	r1 := s.retrieve('msg:abc123') or { panic('expected record') }
	assert r1.content == 'hello native memory'
	assert r1.access_count == 1
	assert r1.conversation_id.len == 200
	assert !r1.conversation_id.contains('/')
	assert !r1.conversation_id.contains(' ')
	assert r1.stored_at.ends_with('Z')

	r2 := s.retrieve('abc123') or { panic('expected msg: fallback') }
	assert r2.storage_key == 'msg:abc123'
	assert r2.access_count == 2

	// Empty conversation_id falls back to 'unknown'
	_ := s.store(MemoryRecord{
		storage_key: 'mem_unknown_conv'
		content:     'no conv'
	}) or { panic(err) }
	r3 := s.retrieve('mem_unknown_conv') or { panic('expected record') }
	assert r3.conversation_id == 'unknown'
	assert r3.record_type == 'memory'
}

fn test_wal_persistence_eviction_backfill_and_compact() {
	tmp_dir := os.join_path(os.temp_dir(), 'v_mem_store_test_${time.utc().unix_nano()}')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	mut s := new_native_memory_store(tmp_dir) or { panic(err) }
	s.max_entries = 2

	now := time.utc().unix()
	_ := s.store(MemoryRecord{
		storage_key:   'k1'
		content:       'first cold record'
		stored_unix:   now - 30
		accessed_unix: now - 30
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key:   'k2'
		content:       'second record'
		stored_unix:   now - 20
		accessed_unix: now - 20
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key:   'k3'
		content:       'third record'
		stored_unix:   now - 10
		accessed_unix: now - 10
	}) or { panic(err) }

	// k1 was evicted from hot tier (max_entries=2), but cold WAL backfill retrieves it
	assert 'k1' !in s.hot
	r1 := s.retrieve('k1') or { panic('expected cold WAL backfill for k1') }
	assert r1.content == 'first cold record'
	assert r1.access_count == 1
	assert 'k1' in s.hot

	// Delete k2 and verify tombstone + compact
	assert s.delete('k2') == true
	assert s.delete('k2') == false
	assert s.retrieve('k2') == none

	kept := s.compact() or { panic(err) }
	assert kept == 2

	// Reopen store from WAL and verify replay
	mut s2 := new_native_memory_store(tmp_dir) or { panic(err) }
	assert s2.retrieve('k1') != none
	assert s2.retrieve('k2') == none
	assert s2.retrieve('k3') != none
}

fn test_validate_storage_key_hardening_and_tenant_prefix_boundary() {
	tmp_dir := os.join_path(os.temp_dir(), 'v_mem_key_harden_${time.utc().unix_nano()}')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut s := new_native_memory_store(tmp_dir) or { panic(err) }
	defer {
		s.close()
	}
	// Backslash, ASCII CTL/DEL, C1 CTL, bidi controls, and invalid UTF-8 must all fail closed.
	mut bad_keys := [
		'',
		'/abs',
		'../esc',
		'a/../b',
		'a//b',
		'a/',
		'.',
		'./a',
		'a/./b',
		'a/.',
		'a\\b',
		'a\x00b',
		'a\x07b',
		'a\tb',
		'a\nb',
		'a\rb',
		'a\x1fb',
		'a\x7fb',
		[u8(`a`), 0xc2, 0x80, `b`].bytestr(), // C1 U+0080
		[u8(`a`), 0xc2, 0x9f, `b`].bytestr(), // C1 U+009F
		[u8(`a`), 0xd8, 0x9c, `b`].bytestr(), // U+061C ALM
		[u8(`a`), 0xe2, 0x80, 0x8e, `b`].bytestr(), // U+200E LRM
		[u8(`a`), 0xe2, 0x80, 0x8f, `b`].bytestr(), // U+200F RLM
		[u8(`a`), 0xe2, 0x80, 0xaa, `b`].bytestr(), // U+202A LRE
		[u8(`a`), 0xe2, 0x80, 0xae, `b`].bytestr(), // U+202E RLO
		[u8(`a`), 0xe2, 0x81, 0xa6, `b`].bytestr(), // U+2066 LRI
		[u8(`a`), 0xe2, 0x81, 0xa9, `b`].bytestr(), // U+2069 PDI
		[u8(0xc0), 0x80].bytestr(), // overlong 2-byte
		[u8(0xe0), 0x80, 0xaf].bytestr(), // overlong 3-byte
		[u8(0xf0), 0x80, 0x80, 0xaf].bytestr(), // overlong 4-byte
		[u8(0xed), 0xa0, 0x80].bytestr(), // UTF-16 surrogate
		[u8(0xf4), 0x90, 0x80, 0x80].bytestr(), // > U+10FFFF
		[u8(0xe2), 0x80].bytestr(), // truncated sequence
		[u8(0x80)].bytestr(), // stray continuation
		[u8(0xff)].bytestr(), // invalid lead byte
	]
	for bad in bad_keys {
		mut store_err := false
		_ := s.store(MemoryRecord{
			storage_key: bad
			content:     'x'
		}) or {
			store_err = true
			''
		}
		assert store_err, 'store must reject invalid key bytes=${bad.bytes().hex()}'
		assert s.retrieve(bad) == none, 'retrieve must reject invalid key bytes=${bad.bytes().hex()}'
		assert !s.delete(bad), 'delete must reject invalid key bytes=${bad.bytes().hex()}'
		assert s.list(MemoryFilter{ key_prefix: bad }, 10).len == 0
		assert s.search('hello', MemoryFilter{ key_prefix: bad }, 10).len == 0
	}

	// Valid UTF-8 positive control passes write/read/list/search.
	utf8_key := 'tenant_a/café-日本語-🚀'
	_ := s.store(MemoryRecord{
		storage_key: utf8_key
		content:     'unicode token alpha'
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key: 'tenant_ab/other'
		content:     'unicode token alpha'
	}) or { panic(err) }
	got := s.retrieve(utf8_key) or { panic('expected valid UTF-8 record') }
	assert got.storage_key == utf8_key

	// Trailing-'/' delimiter boundary prevents tenant_a from matching tenant_ab.
	la := s.list(MemoryFilter{ key_prefix: 'tenant_a' }, 10)
	assert la.len == 1 && la[0].storage_key == utf8_key
	la_slash := s.list(MemoryFilter{ key_prefix: 'tenant_a/' }, 10)
	assert la_slash.len == 1 && la_slash[0].storage_key == utf8_key
	sa := s.search('unicode', MemoryFilter{ key_prefix: 'tenant_a' }, 10)
	assert sa.len == 1 && sa[0].storage_key == utf8_key

	// Corrupt WAL record with invalid storage_key must be skipped on replay (read/list/write parity).
	s.close()
	wal_path := os.join_path(tmp_dir, 'memories.jsonl')
	existing := os.read_file(wal_path) or { panic(err) }
	os.write_file(wal_path, existing + '{"storage_key":"bad\\\\key","content":"unicode token alpha"}\n') or {
		panic(err)
	}
	mut s_re := new_native_memory_store(tmp_dir) or { panic(err) }
	defer {
		s_re.close()
	}
	assert s_re.list(MemoryFilter{}, 20).len == 2
	assert s_re.retrieve('bad\\key') == none
	assert s_re.list(MemoryFilter{ key_prefix: 'tenant_a//' }, 10).len == 0
	assert s_re.list(MemoryFilter{ key_prefix: './tenant_a' }, 10).len == 0
	// apply_wal_delta_offsets must fail closed on invalid storage_key so compact never writes it.
	mut d_offs := map[string]i64{}
	mut delta_bad := false
	apply_wal_delta_offsets('{"storage_key":"a//b","content":"x"}\n', 0, mut d_offs) or {
		delta_bad = true
	}
	assert delta_bad, 'apply_wal_delta_offsets must reject invalid storage_key'
}

fn test_cleanup_expired() {
	mut s := new_native_memory_store('') or { panic(err) }
	now := time.utc().unix()

	_ := s.store(MemoryRecord{
		storage_key: 'exp_1'
		content:     'expired item'
		stored_unix: now - 100
		ttl_sec:     10
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key: 'live_1'
		content:     'live item'
		stored_unix: now
		ttl_sec:     3600
	}) or { panic(err) }

	assert s.cleanup_expired(true) == 1
	assert s.cleanup_expired(false) == 1
	assert s.cleanup_expired(false) == 0
	assert s.retrieve('exp_1') == none
	assert s.retrieve('live_1') != none
}

fn test_hybrid_search_and_list() {
	mut s := new_native_memory_store('') or { panic(err) }
	now := time.utc().unix()

	_ := s.store(MemoryRecord{
		storage_key:     'doc_bm25'
		content:         'distributed consensus raft leader election protocol'
		title:           'Raft Notes'
		tags:            ['systems', 'consensus']
		conversation_id: 'conv_a'
		record_type:     'memory'
		stored_unix:     now - 100
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key:     'doc_code'
		content:         'fix error code ERR_QUOTA_9941 in payment_gateway_v2'
		title:           'Incident'
		tags:            ['ops']
		conversation_id: 'conv_a'
		record_type:     'message'
		stored_unix:     now - 50
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key:     'doc_other'
		content:         'go language routines and channels'
		title:           'Go Notes'
		tags:            ['lang']
		conversation_id: 'conv_b'
		record_type:     'memory'
		stored_unix:     now - 10
	}) or { panic(err) }

	// BM25 + RRF search
	res1 := s.search('raft consensus', MemoryFilter{
		conversation_id: 'conv_a'
	}, 5)
	assert res1.len >= 1
	assert res1[0].storage_key == 'doc_bm25'

	// Character 3-gram substring/code/ID parity
	res2 := s.search('QUOTA_9941', MemoryFilter{}, 5)
	assert res2.len >= 1
	assert res2[0].storage_key == 'doc_code'

	// Short query (< 3 chars) case-insensitive substring fallback
	res3 := s.search('GO', MemoryFilter{}, 5)
	assert res3.len >= 1
	assert res3[0].storage_key == 'doc_other'

	// List newest first + filter
	listed := s.list(MemoryFilter{
		conversation_id: 'conv_a'
	}, 10)
	assert listed.len == 2
	assert listed[0].storage_key == 'doc_code'
	assert listed[1].storage_key == 'doc_bm25'

	tagged := s.list(MemoryFilter{
		tag:         'ops'
		record_type: 'message'
	}, 10)
	assert tagged.len == 1
	assert tagged[0].storage_key == 'doc_code'
}

fn test_execute_memory_tool_parity() {
	mut s := new_native_memory_store('') or { panic(err) }

	// store_memory rejects empty/whitespace content
	empty_res := s.execute_memory_tool('store_memory', '{"content":"   "}', 'c1')
	assert empty_res.contains('"success":false')

	// store_memory with long content (> 300 chars) and no title
	long_content := 'Remember the deployment checklist: ' + 'x'.repeat(350)
	store_res := s.execute_memory_tool('store_memory', '{"content":"${long_content}","tags":["deploy","ops"]}',
		'c1')
	parsed_store := json2.decode[json2.Any](store_res) or { panic(err) }
	store_map := parsed_store.as_map()
	assert store_map['success'] or { json2.Any(false) }.bool() == true
	stored_key := store_map['storage_key'] or { json2.Any('') }.str()
	assert stored_key.starts_with('memory_')
	assert stored_key.len == 'memory_'.len + 12

	// retrieve_stored_message found
	ret_res := s.execute_memory_tool('retrieve_stored_message', '{"storage_key":"${stored_key}"}',
		'c1')
	assert ret_res.contains('"success":true')
	assert ret_res.contains('"storage_key":"${stored_key}"')

	// retrieve_stored_message not found
	miss_res := s.execute_memory_tool('retrieve_stored_message', '{"storage_key":"missing_key"}',
		'c1')
	assert miss_res.contains('"success":false')
	assert miss_res.contains("no stored message for key 'missing_key'")

	// search_stored_messages with limit clamping and 300-char snippet
	search_res := s.execute_memory_tool('search_stored_messages', '{"query":"deployment checklist","conversation_id":"c1","limit":999}',
		'c1')
	parsed_search := json2.decode[json2.Any](search_res) or { panic(err) }
	search_map := parsed_search.as_map()
	assert search_map['success'] or { json2.Any(false) }.bool() == true
	assert search_map['count'] or { json2.Any(0) }.int() == 1
	results := search_map['results'] or { json2.Any([]json2.Any{}) }.as_array()
	first_res := results[0].as_map()
	snippet := first_res['snippet'] or { json2.Any('') }.str()
	assert snippet.len == 300

	// list_memories
	list_res := s.execute_memory_tool('list_memories', '{"conversation_id":"c1","tag":"deploy"}',
		'c1')
	assert list_res.contains('"success":true')
	assert list_res.contains('"count":1')

	// delete_memory
	del_res := s.execute_memory_tool('delete_memory', '{"storage_key":"${stored_key}"}',
		'c1')
	assert del_res.contains('"success":true')
	assert del_res.contains('"deleted":true')

	del_res2 := s.execute_memory_tool('delete_memory', '{"storage_key":"${stored_key}"}',
		'c1')
	assert del_res2.contains('"deleted":false')

	// store_memory with empty/whitespace tags filters them out (kills memory_store.v:1353 > -> >=).
	tag_res := s.execute_memory_tool('store_memory', '{"content":"alpha tenant note","tags":["","   ","real"]}',
		'caller_conv')
	parsed_tag := json2.decode[json2.Any](tag_res) or { panic(err) }
	tag_key := (parsed_tag.as_map()['storage_key'] or { json2.Any('') }).str()
	tag_rec := s.retrieve(tag_key) or { panic('expected tagged record') }
	assert tag_rec.tags == ['real']

	// search_stored_messages pins caller conv_id over mismatched JSON conversation_id
	// (kills memory_store.v:865 != -> ==).
	_ := s.execute_memory_tool('store_memory', '{"content":"alpha other tenant note"}',
		'other_conv')
	iso_res := s.execute_memory_tool('search_stored_messages', '{"query":"alpha","conversation_id":"other_conv","limit":10}',
		'caller_conv')
	iso_map := (json2.decode[json2.Any](iso_res) or { panic(err) }).as_map()
	assert (iso_map['count'] or { json2.Any(0) }).int() == 1
	iso_items := (iso_map['results'] or { json2.Any([]json2.Any{}) }).as_array()
	assert (iso_items[0].as_map()['storage_key'] or { json2.Any('') }).str() == tag_key

	// Unknown tool
	unk_res := s.execute_memory_tool('nonexistent_tool', '{}', 'c1')
	assert unk_res.contains('"success":false')
}

fn test_has_memory_tool_name() {
	assert has_memory_tool_name(['web_search', 'read_file']) == false
	assert has_memory_tool_name(['']) == false
	assert has_memory_tool_name(['retrieve_stored_message']) == true
	assert has_memory_tool_name(['search_stored_messages']) == true
	assert has_memory_tool_name(['store_memory']) == true
	assert has_memory_tool_name(['custom_msg_store_v2']) == true
	assert has_memory_tool_name(['SEARCH_MEMORY']) == true
	assert has_memory_tool_name(['search_stored']) == true
	assert has_memory_tool_name(['find_stored']) == true
	assert has_memory_tool_name(['retrieve_stored']) == true
	assert has_memory_tool_name(['save_memory']) == true
	assert has_memory_tool_name(['recall_memory']) == true
}

fn test_concurrent_writer_and_compact_torture() {
	tmp_dir := os.join_path(os.temp_dir(), 'v_mem_store_compact_race_${time.utc().unix_nano()}')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut s := new_native_memory_store(tmp_dir) or { panic(err) }
	defer {
		s.close()
	}
	s.max_entries = 8
	now := time.utc().unix()
	seed_count := 40
	for i in 0 .. seed_count {
		_ := s.store(MemoryRecord{
			storage_key: 'seed_${i}'
			content:     'seed_val_${i}'
			stored_unix: now
			ttl_sec:     3600
		}) or { panic(err) }
	}
	// Verify exact byte offsets and fail-closed JSON decode in apply_wal_delta_offsets.
	l0 := '{"storage_key":"a","content":"1"}\n'
	l1 := '{"storage_key":"b","content":"1"}\n'
	l2 := '{"storage_key":"a","deleted":true}\n'
	l3 := '{"storage_key":"b","content":"2"}\n'
	l4 := '{"storage_key":"c","content":"1"}\n'
	l5 := '{"storage_key":"c","deleted":true}\n'
	l6 := '{"storage_key":"c","content":"3"}\n'
	mut test_offsets := map[string]i64{}
	delta_sample := l0 + l1 + l2 + l3 + l4 + l5 + l6
	apply_wal_delta_offsets(delta_sample, 100, mut test_offsets) or { panic(err) }
	assert 'a' !in test_offsets
	assert test_offsets['b'] == 100 + i64(l0.len + l1.len + l2.len)
	assert test_offsets['c'] == 100 + i64(l0.len + l1.len + l2.len + l3.len + l4.len + l5.len)
	if _ := apply_wal_delta_offsets('{not_json}\n', 0, mut test_offsets) {
		assert false, 'expected corrupt delta record to fail closed'
	}

	num_writers := 4
	per_writer := 35
	mut stop_flag := stdatomic.new_atomic(i64(0))
	mut compact_errs := stdatomic.new_atomic(i64(0))
	mut compact_runs := stdatomic.new_atomic(i64(0))
	mut read_errs := stdatomic.new_atomic(i64(0))

	mut compactors := []thread{}
	for _ in 0 .. 2 {
		compactors << spawn fn [mut s, stop_flag, compact_errs, compact_runs] () {
			for stop_flag.load() == 0 {
				_ = s.compact() or {
					compact_errs.add(1)
					0
				}
				compact_runs.add(1)
			}
		}()
	}

	mut readers := []thread{}
	readers << spawn fn [mut s, stop_flag, seed_count, read_errs] () {
		mut idx := 0
		for stop_flag.load() == 0 && idx < 4000 {
			k := 'seed_${idx % seed_count}'
			rec := s.retrieve(k) or {
				read_errs.add(1)
				MemoryRecord{}
			}
			if rec.content != 'seed_val_${idx % seed_count}' {
				read_errs.add(1)
			}
			idx++
		}
	}()

	mut writers := []thread{}
	for wid in 0 .. num_writers {
		writers << spawn fn [mut s, wid, per_writer, now] () {
			for i in 0 .. per_writer {
				key := 'w${wid}_${i}'
				_ := s.store(MemoryRecord{
					storage_key: key
					content:     'v1_${wid}_${i}'
					stored_unix: now
					ttl_sec:     3600
				}) or { panic(err) }
				if i % 2 == 0 {
					_ := s.store(MemoryRecord{
						storage_key: key
						content:     'v2_${wid}_${i}'
						stored_unix: now
						ttl_sec:     3600
					}) or { panic(err) }
				}
				if i % 3 == 0 {
					assert s.delete(key) == true
					if i % 6 == 0 {
						_ := s.store(MemoryRecord{
							storage_key: key
							content:     'v3_${wid}_${i}'
							stored_unix: now
							ttl_sec:     3600
						}) or { panic(err) }
					}
				}
			}
		}()
	}
	writers.wait()
	stop_flag.store(1)
	compactors.wait()
	readers.wait()
	assert compact_errs.load() == 0
	assert read_errs.load() == 0
	assert compact_runs.load() >= 1
	assert s.compact_delta_replays >= 1, 'expected at least one concurrent compact delta replay'

	mut expected_live := seed_count
	for wid in 0 .. num_writers {
		for i in 0 .. per_writer {
			if !(i % 3 == 0 && i % 6 != 0) {
				expected_live++
			}
		}
	}
	final_kept := s.compact() or { panic(err) }
	assert final_kept == expected_live

	// Verify live in-memory + cold WAL retrieval AND fresh reopen parity.
	mut s2 := new_native_memory_store(tmp_dir) or { panic(err) }
	defer {
		s2.close()
	}
	for i in 0 .. seed_count {
		k := 'seed_${i}'
		r1 := s.retrieve(k) or { panic('lost seed key ${k} live') }
		r2 := s2.retrieve(k) or { panic('lost seed key ${k} after reload') }
		assert r1.content == 'seed_val_${i}'
		assert r2.content == 'seed_val_${i}'
	}
	for wid in 0 .. num_writers {
		for i in 0 .. per_writer {
			k := 'w${wid}_${i}'
			if i % 3 == 0 && i % 6 != 0 {
				assert s.retrieve(k) == none, 'deleted key ${k} resurrected live'
				assert s2.retrieve(k) == none, 'deleted key ${k} resurrected on reload'
			} else {
				want := if i % 6 == 0 {
					'v3_${wid}_${i}'
				} else if i % 2 == 0 {
					'v2_${wid}_${i}'
				} else {
					'v1_${wid}_${i}'
				}
				r1 := s.retrieve(k) or { panic('lost live key ${k}') }
				r2 := s2.retrieve(k) or { panic('lost reloaded key ${k}') }
				assert r1.content == want, 'live mismatch for ${k}: got ${r1.content}, want ${want}'
				assert r2.content == want, 'reload mismatch for ${k}: got ${r2.content}, want ${want}'
			}
		}
	}
}

fn test_w8c2_08_shadow_delete_removes_all_candidates_across_replay() {
	tmp_dir := os.join_path(os.temp_dir(), 'v_mem_shadow_del_${time.utc().unix_nano()}')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut s := new_native_memory_store(tmp_dir) or { panic(err) }
	s.max_entries = 1 // force mixed cold + hot residency across foo and msg:foo
	_ := s.store(MemoryRecord{
		storage_key: 'foo'
		content:     'plain foo'
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key: 'msg:foo'
		content:     'msg foo'
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key: 'bar'
		content:     'plain bar'
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key: 'msg:bar'
		content:     'msg bar'
	}) or { panic(err) }

	// Deleting 'foo' removes BOTH 'foo' and 'msg:foo' atomically in one WAL batch.
	assert s.delete('foo') == true
	assert s.retrieve('foo') == none
	assert s.retrieve('msg:foo') == none
	assert s.delete('foo') == false
	assert s.list(MemoryFilter{}, 20).all(it.storage_key !in ['foo', 'msg:foo'])
	assert s.search('foo', MemoryFilter{}, 20).all(it.storage_key !in ['foo', 'msg:foo'])

	// Deleting 'msg:bar' removes only 'msg:bar', leaving unprefixed 'bar' intact.
	assert s.delete('msg:bar') == true
	assert s.retrieve('msg:bar') == none
	assert (s.retrieve('bar') or { panic('expected bar to remain') }).content == 'plain bar'
	s.close()

	mut s2 := new_native_memory_store(tmp_dir) or { panic(err) }
	defer {
		s2.close()
	}
	assert s2.retrieve('foo') == none
	assert s2.retrieve('msg:foo') == none
	assert s2.list(MemoryFilter{}, 20).all(it.storage_key !in ['foo', 'msg:foo'])
	assert s2.search('foo', MemoryFilter{}, 20).all(it.storage_key !in ['foo', 'msg:foo'])
	assert s2.retrieve('msg:bar') == none
	assert (s2.retrieve('bar') or { panic('expected bar after replay') }).content == 'plain bar'
	assert (s2.compact() or { panic(err) }) == 1
	s2.close()

	mut s3 := new_native_memory_store(tmp_dir) or { panic(err) }
	defer {
		s3.close()
	}
	assert s3.retrieve('foo') == none
	assert s3.retrieve('msg:foo') == none
	assert (s3.retrieve('bar') or { panic('expected bar after compact') }).content == 'plain bar'
}

fn test_delete_memory_cross_conversation_isolation_and_compact_strict_cold() {
	tmp_dir := os.join_path(os.temp_dir(), 'v_mem_cross_conv_${time.utc().unix_nano()}')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut s := new_native_memory_store(tmp_dir) or { panic(err) }
	s.max_entries = 1 // force cold + hot split across candidates
	_ := s.store(MemoryRecord{
		storage_key:     'foo'
		content:         'owned by conv_a'
		conversation_id: 'conv_a'
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key:     'msg:foo'
		content:         'owned by conv_b'
		conversation_id: 'conv_b'
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key:     'msg:baz'
		content:         'only conv_b'
		conversation_id: 'conv_b'
	}) or { panic(err) }

	// conv_a deleting 'foo' must delete ONLY 'foo' and leave conv_b's 'msg:foo' intact.
	res_a := s.execute_memory_tool('delete_memory', '{"storage_key":"foo"}', 'conv_a')
	assert res_a.contains('"deleted":true')
	assert (s.retrieve('msg:foo') or { panic('conv_b msg:foo must survive') }).content == 'owned by conv_b'
	ret_b := s.execute_memory_tool('retrieve_stored_message', '{"storage_key":"foo"}', 'conv_b')
	assert ret_b.contains('"success":true') && ret_b.contains('owned by conv_b')

	// conv_a trying to delete 'baz' (only conv_b owns 'msg:baz') must return deleted:false.
	res_miss := s.execute_memory_tool('delete_memory', '{"storage_key":"baz"}', 'conv_a')
	assert res_miss.contains('"deleted":false')
	assert (s.retrieve('msg:baz') or { panic('conv_b msg:baz must survive') }).content == 'only conv_b'
	s.close()

	mut s2 := new_native_memory_store(tmp_dir) or { panic(err) }
	assert (s2.retrieve('msg:foo') or { panic('conv_b msg:foo lost on replay') }).content == 'owned by conv_b'
	assert (s2.retrieve('msg:baz') or { panic('conv_b msg:baz lost on replay') }).content == 'only conv_b'
	assert s2.execute_memory_tool('retrieve_stored_message', '{"storage_key":"foo"}', 'conv_a').contains('"success":false')
	s2.close()

	// Corrupting a cold WAL record must make compact() fail closed without overwriting memories.jsonl.
	wal_path := os.join_path(tmp_dir, 'memories.jsonl')
	mut s3 := new_native_memory_store(tmp_dir) or { panic(err) }
	s3.max_entries = 1
	_ := s3.store(MemoryRecord{
		storage_key: 'cold_keep'
		content:     'must not vanish'
	}) or { panic(err) }
	_ := s3.store(MemoryRecord{
		storage_key: 'hot_keep'
		content:     'latest hot'
	}) or { panic(err) }
	assert 'cold_keep' !in s3.hot
	cold_off := s3.offset_map['cold_keep'] or { panic('expected cold_keep offset') }
	mut raw := os.read_bytes(wal_path) or { panic(err) }
	raw[int(cold_off) + 25] ^= u8(0x01)
	os.write_file_array(wal_path, raw) or { panic(err) }
	if _ := s3.compact() {
		s3.close()
		assert false, 'compact() must fail closed on corrupt cold WAL record'
	}
	assert (os.read_bytes(wal_path) or { panic(err) }).len == raw.len
	s3.close()
}

fn test_w8c3_01_wal_crc32c_framing_and_extended_key_wiring() {
	tmp_dir := os.join_path(os.temp_dir(), 'v_mem_wal_crc_${time.utc().unix_nano()}')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut s := new_native_memory_store(tmp_dir) or { panic(err) }
	// Extended W8C2-07 rules wired through NativeMemoryStore across read/list/write/delete.
	for bad in [
		'foo:bar',
		'seg ',
		'seg.',
		'NUL.txt',
		'com²',
		[u8(`a`), 0xe2, 0x80, 0xa8, `b`].bytestr(),
		[u8(`a`), 0xe2, 0x80, 0xa9, `b`].bytestr(),
		[u8(`a`), 0xe2, 0x80, 0x8b, `b`].bytestr(),
		[u8(0xed), 0xa0, 0x80].bytestr(),
	] {
		if _ := s.store(MemoryRecord{ storage_key: bad, content: 'x' }) {
			assert false, 'store must reject ${bad.bytes().hex()}'
		}
		assert s.retrieve(bad) == none
		assert !s.delete(bad)
		assert s.list(MemoryFilter{ key_prefix: bad }, 5).len == 0
	}

	_ := s.store(MemoryRecord{ storage_key: 'f1', content: 'alpha payload 1' }) or { panic(err) }
	_ := s.store(MemoryRecord{ storage_key: 'f2', content: 'alpha payload 2' }) or { panic(err) }
	s.close()

	wal_path := os.join_path(tmp_dir, 'memories.jsonl')
	orig := os.read_file(wal_path) or { panic(err) }
	lines := orig.split_into_lines()
	assert lines.len == 2
	assert lines[0].starts_with('ESW1:') && lines[1].starts_with('ESW1:')

	// Single-bit flip in CRC field and mid-line payload must fail closed on replay AND direct read.
	for flip_pos in [15, lines[0].len / 2, lines[0].len - 2] {
		mut corrupt_bytes := orig.bytes()
		corrupt_bytes[flip_pos] ^= u8(0x01)
		os.write_file(wal_path, corrupt_bytes.bytestr()) or { panic(err) }
		if _ := new_native_memory_store(tmp_dir) {
			assert false, 'replay must fail closed on bit flip at ${flip_pos}'
		}
		if _ := read_wal_at_unlocked(wal_path, -1, 0) {
			assert false, 'read_wal_at_unlocked must fail closed on bit flip at ${flip_pos}'
		}
	}

	// apply_wal_delta_offsets fails closed on a 1-bit flip in a framed delta line.
	mut offsets := map[string]i64{}
	apply_wal_delta_offsets(orig, 50, mut offsets) or { panic(err) }
	assert offsets['f1'] == 50
	assert offsets['f2'] == 50 + i64(lines[0].len + 1)
	mut bad_delta := orig.bytes()
	bad_delta[lines[0].len / 2] ^= u8(0x01)
	if _ := apply_wal_delta_offsets(bad_delta.bytestr(), 0, mut offsets) {
		assert false, 'compact delta check must fail closed on 1-bit flip'
	}

	// Legacy unframed JSONL remains readable on replay and upgrades to ESW1 on compact().
	legacy_line := '{"storage_key":"leg1","content":"legacy val"}\n'
	os.write_file(wal_path, legacy_line) or { panic(err) }
	mut s_leg := new_native_memory_store(tmp_dir) or { panic(err) }
	assert (s_leg.retrieve('leg1') or { panic('expected legacy record') }).content == 'legacy val'
	assert (s_leg.compact() or { panic(err) }) == 1
	s_leg.close()
	upgraded := os.read_file(wal_path) or { panic(err) }
	assert upgraded.starts_with('ESW1:')
}

fn test_store_drains_paused_writers_via_compact_and_fails_closed_when_aborted() {
	tmp_dir := os.join_path(os.temp_dir(), 'v_mem_store_pause_drain_${time.utc().unix_nano()}')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut s := new_native_memory_store(tmp_dir) or { panic(err) }
	defer {
		s.close()
	}
	_ := s.store(MemoryRecord{
		storage_key: 'seed'
		content:     'before pause'
	}) or { panic(err) }

	// When writers_paused=true and !aborted, store() drains via compact(), clears pause, and persists.
	s.mu.lock()
	s.wal_valve.writers_paused = true
	s.wal_valve.aborted = false
	s.mu.unlock()
	k := s.store(MemoryRecord{
		storage_key: 'after_pause'
		content:     'drained cleanly'
	}) or { panic('store must drain writers_paused via compact, got: ${err}') }
	assert k == 'after_pause'
	assert !s.wal_valve.writers_paused
	assert !s.wal_valve.aborted
	got := s.retrieve('after_pause') or { panic('expected persisted after_pause record') }
	assert got.content == 'drained cleanly'

	// When aborted=true and writers_paused=false, line 213 alone must fail closed with WAL_VALVE_ABORT.
	s.mu.lock()
	s.wal_valve.aborted = true
	s.wal_valve.abort_reason = 'injected fatal wal abort'
	s.wal_valve.writers_paused = false
	s.mu.unlock()
	mut got_abort := false
	mut abort_msg := ''
	_ := s.store(MemoryRecord{
		storage_key: 'blocked_after_abort'
		content:     'must not persist'
	}) or {
		got_abort = true
		abort_msg = err.msg()
		''
	}
	assert got_abort
	assert abort_msg.contains(wal_valve_abort_code)
	assert abort_msg.contains('injected fatal wal abort')
	assert s.wal_valve.aborted
	assert !s.wal_valve.writers_paused
	assert s.retrieve('blocked_after_abort') == none
	mut compact_abort := false
	mut compact_abort_msg := ''
	_ := s.compact() or {
		compact_abort = true
		compact_abort_msg = err.msg()
		0
	}
	assert compact_abort
	assert compact_abort_msg.contains(wal_valve_abort_code)
	assert compact_abort_msg.contains('injected fatal wal abort')
	assert s.wal_valve.aborted
}

fn test_replay_wal_safe_open_streaming_chunks_and_line_cap() {
	tmp_dir := os.join_path(os.temp_dir(), 'v_mem_store_replay_c5_${time.utc().unix_nano()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	// 1. Symlink WAL must be rejected by O_NOFOLLOW safe open.
	target_path := os.join_path(tmp_dir, 'real_target.jsonl')
	os.write_file(target_path, '') or { panic(err) }
	sym_dir := os.join_path(tmp_dir, 'sym')
	os.mkdir_all(sym_dir) or { panic(err) }
	sym_wal := os.join_path(sym_dir, 'memories.jsonl')
	os.symlink(target_path, sym_wal) or { panic(err) }
	if _ := new_native_memory_store(sym_dir) {
		assert false, 'replay_wal_locked must reject symlink WAL'
	}

	// 2. Non-regular WAL path (directory) must be rejected by fstat is_reg().
	dir_wal_root := os.join_path(tmp_dir, 'dirwal')
	os.mkdir_all(os.join_path(dir_wal_root, 'memories.jsonl')) or { panic(err) }
	if _ := new_native_memory_store(dir_wal_root) {
		assert false, 'replay_wal_locked must reject directory WAL'
	}

	// 3. Regular WAL streams across tiny 17-byte chunks, incl. trailing line without newline.
	reg_dir := os.join_path(tmp_dir, 'reg')
	os.mkdir_all(reg_dir) or { panic(err) }
	reg_wal := os.join_path(reg_dir, 'memories.jsonl')
	now_unix := time.utc().unix()
	l1 := '{"storage_key":"c1","content":"alpha chunk spanning boundary","stored_unix":${now_unix},"ttl_sec":86400}\n'
	l2 := '{"storage_key":"c2","content":"beta trailing without newline","stored_unix":${now_unix + 1},"ttl_sec":86400}'
	os.write_file(reg_wal, l1 + l2) or { panic(err) }
	mut s_reg := new_native_memory_store(reg_dir) or { panic(err) }
	s_reg.close()

	mut s_chunk := &NativeMemoryStore{
		wal_path:       reg_wal
		wal_fd:         -1
		hot:            map[string]MemoryRecord{}
		lru_prev:       map[string]string{}
		lru_next:       map[string]string{}
		offset_map:     map[string]i64{}
		wal_fd_retired: map[u64]RetiredWalFd{}
	}
	fd := sys.open(reg_wal, sys.o_rdonly | disk_open_safe_flags)
	assert fd >= 0
	defer {
		checked_close(fd, 'test_chunk_wal')
	}
	bytes_read := s_chunk.replay_wal_from_fd_locked(fd, 17, 10) or { panic(err) }
	assert bytes_read == i64(l1.len + l2.len)
	assert s_chunk.offset_map['c1'] == 0
	assert s_chunk.offset_map['c2'] == i64(l1.len)
	assert (s_chunk.retrieve('c1') or { panic('missing c1') }).content == 'alpha chunk spanning boundary'
	assert (s_chunk.retrieve('c2') or { panic('missing c2') }).content == 'beta trailing without newline'

	// 3b. chunk_size <= 0 falls back to default buffer size; max_offset_entries rejects cap+1 on replay.
	mut s_cap := &NativeMemoryStore{
		wal_path:       reg_wal
		wal_fd:         -1
		hot:            map[string]MemoryRecord{}
		lru_prev:       map[string]string{}
		lru_next:       map[string]string{}
		offset_map:     map[string]i64{}
		wal_fd_retired: map[u64]RetiredWalFd{}
	}
	cfd := sys.open(reg_wal, sys.o_rdonly | disk_open_safe_flags)
	assert cfd >= 0
	defer {
		checked_close(cfd, 'test_cap_wal')
	}
	mut replay_cap_err := false
	_ = s_cap.replay_wal_from_fd_locked(cfd, 0, 1) or {
		replay_cap_err = err.msg().contains('offset_map limit reached')
		0
	}
	assert replay_cap_err
	mut s_def := &NativeMemoryStore{
		wal_path:       reg_wal
		wal_fd:         -1
		hot:            map[string]MemoryRecord{}
		lru_prev:       map[string]string{}
		lru_next:       map[string]string{}
		offset_map:     map[string]i64{}
		wal_fd_retired: map[u64]RetiredWalFd{}
	}
	dfd := sys.open(reg_wal, sys.o_rdonly | disk_open_safe_flags)
	assert dfd >= 0
	defer {
		checked_close(dfd, 'test_def_chunk_wal')
	}
	assert (s_def.replay_wal_from_fd_locked(dfd, 0, 2) or { panic(err) }) == i64(l1.len + l2.len)
	assert s_def.offset_map.len == 2

	// 4. Line exceeding max_raw_line must fail closed during streaming replay.
	over_wal := os.join_path(tmp_dir, 'over.jsonl')
	max_raw := memory_store_max_wal_line_bytes + wal_codec.wal_frame_header_bytes
	over_buf := []u8{len: max_raw + 1, init: u8(`a`)}
	os.write_file_array(over_wal, over_buf) or { panic(err) }
	ofd := sys.open(over_wal, sys.o_rdonly | disk_open_safe_flags)
	assert ofd >= 0
	defer {
		checked_close(ofd, 'test_over_wal')
	}
	mut over_err := false
	_ = s_chunk.replay_wal_from_fd_locked(ofd, 65536, 10) or {
		over_err = err.msg().contains('exceeds cap')
		0
	}
	assert over_err
}

fn test_offset_map_cap_and_bounded_cold_list_search_compact() {
	tmp_dir := os.join_path(os.temp_dir(), 'v_mem_store_cap_c5_${time.utc().unix_nano()}')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut s := new_native_memory_store(tmp_dir) or { panic(err) }
	defer {
		s.close()
	}
	// Offset-map cap boundary: len=1 allows new key; len=2 allows overwrite, rejects new key.
	s.offset_map['k1'] = 0
	s.check_offset_map_cap_locked('k2', 2) or { panic('cap=2 must allow 2nd key: ${err}') }
	s.offset_map['k2'] = 10
	s.check_offset_map_cap_locked('k1', 2) or { panic('cap=2 must allow overwrite of existing key: ${err}') }
	mut cap_rejected := false
	s.check_offset_map_cap_locked('k3', 2) or { cap_rejected = true }
	assert cap_rejected
	s.offset_map = map[string]i64{}

	// Force cold records (max_entries = 1) for bounded list/search/compact parity.
	s.max_entries = 1
	now_unix := time.utc().unix()
	_ := s.store(MemoryRecord{
		storage_key:     'tenant_a/m1'
		content:         'quantum storage cold alpha'
		conversation_id: 'conv-c5'
		tags:            ['c5']
		stored_unix:     now_unix - 50
		ttl_sec:         999999
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key:     'tenant_a/m2'
		content:         'quantum storage cold beta'
		conversation_id: 'conv-c5'
		tags:            ['c5']
		stored_unix:     now_unix - 10
		ttl_sec:         999999
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key:     'tenant_a/m3'
		content:         'quantum storage tie z'
		conversation_id: 'conv-c5'
		tags:            ['c5']
		stored_unix:     now_unix - 10
		ttl_sec:         999999
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key:     'tenant_b/m4'
		content:         'other tenant ab'
		conversation_id: 'conv-c5'
		tags:            ['c5']
		stored_unix:     now_unix - 1
		ttl_sec:         999999
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key:     'tenant_a/m5'
		content:         'short ab cold match'
		conversation_id: 'conv-c5'
		tags:            ['c5']
		stored_unix:     now_unix - 20
		ttl_sec:         999999
	}) or { panic(err) }
	assert s.hot.len == 1 && s.offset_map.len == 5

	// Bounded list() respects prefix, exact (stored_unix desc, storage_key desc) tie-break, and limit.
	listed := s.list(MemoryFilter{ key_prefix: 'tenant_a' }, 2)
	assert listed.len == 2
	assert listed[0].storage_key == 'tenant_a/m3'
	assert listed[1].storage_key == 'tenant_a/m2'
	assert s.list(MemoryFilter{ key_prefix: 'bad//' }, 5).len == 0

	// Short (<3 chars) and full (>=3 chars) search return bounded matches across cold records.
	short_res := s.search('ab', MemoryFilter{ key_prefix: 'tenant_a' }, 1)
	assert short_res.len == 1 && short_res[0].storage_key == 'tenant_a/m5'
	full_res := s.search('quantum storage', MemoryFilter{ key_prefix: 'tenant_a' }, 2)
	assert full_res.len == 2
	assert full_res[0].storage_key.starts_with('tenant_a/m')
	assert full_res[1].storage_key.starts_with('tenant_a/m')
	full_all := s.search('quantum storage', MemoryFilter{ key_prefix: 'tenant_a' }, 10)
	assert full_all.len == 3 && 'tenant_a/m5' !in full_all.map(it.storage_key)

	// search_quick_score asymmetric arms (tok_hits vs tri_hits) and resolve_filter_ctx conversation_id.
	assert search_quick_score(MemoryRecord{ storage_key: 't1', content: 'xquantityz' }, {
		'quantum': true
	}, ['qua', 'uan', 'ant']) > 0.0
	assert search_quick_score(MemoryRecord{ storage_key: 't2', content: 'zzzzz' }, {
		'quantum': true
	}, ['qua', 'uan', 'ant']) == 0.0
	assert search_quick_score(MemoryRecord{ storage_key: 't3', content: 'quantum' }, {
		'quantum': true
	}, ['xyz']) == 2.0
	conv_ok, conv_pfx, conv_san := resolve_filter_ctx(MemoryFilter{ conversation_id: 'conv/bad id' })
	assert conv_ok && conv_pfx == '' && conv_san == wal_codec.sanitize_conversation_id('conv/bad id') && conv_san != ''
	empty_ok, _, empty_san := resolve_filter_ctx(MemoryFilter{})
	assert empty_ok && empty_san == ''
	assert s.list(MemoryFilter{ conversation_id: 'conv-c5', key_prefix: 'tenant_a' }, 10).len == 4
	assert s.list(MemoryFilter{ conversation_id: 'no-such-conv', key_prefix: 'tenant_a' }, 10).len == 0

	// check_compact_ready_locked expected_wal mismatch branch.
	assert (s.check_compact_ready_locked('') or { panic(err) }) == s.wal_path
	assert (s.check_compact_ready_locked(s.wal_path) or { panic(err) }) == s.wal_path
	assert (s.check_compact_ready_locked('/other/memories.jsonl') or { panic(err) }) == ''

	// Candidate bound helper: cap=3 retains highest (score, stored_unix, storage_key).
	mut cands := []MemoryRecord{}
	mut scores := []f64{}
	insert_search_candidate_bounded(mut cands, mut scores, MemoryRecord{ storage_key: 'a', stored_unix: 10 }, 1.0, 3)
	insert_search_candidate_bounded(mut cands, mut scores, MemoryRecord{ storage_key: 'b', stored_unix: 10 }, 2.0, 3)
	insert_search_candidate_bounded(mut cands, mut scores, MemoryRecord{ storage_key: 'c', stored_unix: 20 }, 2.0, 3)
	insert_search_candidate_bounded(mut cands, mut scores, MemoryRecord{ storage_key: 'd', stored_unix: 10 }, 0.5, 3)
	assert cands.map(it.storage_key) == ['a', 'b', 'c']
	insert_search_candidate_bounded(mut cands, mut scores, MemoryRecord{ storage_key: 'e', stored_unix: 5 }, 3.0, 3)
	assert 'a' !in cands.map(it.storage_key) && 'e' in cands.map(it.storage_key)
	insert_search_candidate_bounded(mut cands, mut scores, MemoryRecord{ storage_key: 'z', stored_unix: 10 }, 2.0, 3)
	assert 'b' !in cands.map(it.storage_key) && 'z' in cands.map(it.storage_key)

	// Streaming compact across >64 KiB flush threshold preserves cold + hot records and drops deleted.
	big_payload := 'x'.repeat(40000)
	_ := s.store(MemoryRecord{ storage_key: 'big1', content: big_payload, ttl_sec: 999999 }) or { panic(err) }
	_ := s.store(MemoryRecord{ storage_key: 'big2', content: big_payload, ttl_sec: 999999 }) or { panic(err) }
	assert s.delete('tenant_b/m4')
	compacted := s.compact() or { panic(err) }
	assert compacted == 6
	assert (s.retrieve('big1') or { panic('missing big1') }).content.len == 40000
	assert (s.retrieve('big2') or { panic('missing big2') }).content.len == 40000
	assert (s.retrieve('tenant_a/m1') or { panic('missing m1') }).content == 'quantum storage cold alpha'
	assert s.retrieve('tenant_b/m4') == none
}
