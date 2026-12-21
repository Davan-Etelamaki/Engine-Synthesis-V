// Scope: Persistent memory store sanitization, WAL durability, expiry cleanup, and hybrid search.
// Targets: store/retrieve, eviction/compact, TTL cleanup, list/search, and execute_memory_tool parity.
// Invariants: WAL state survives replay and expired entries are removed without affecting live records.
module storage

import os
import time
import x.json2

fn test_store_retrieve_and_sanitization() {
	mut s := new_native_memory_store('') or { panic(err) }

	// Reject invalid storage keys
	if _ := s.store(MemoryRecord{
		storage_key: ''
		content: 'bad'
	})
	{
		assert false, 'empty key should fail'
	}
	if _ := s.store(MemoryRecord{
		storage_key: '../etc/passwd'
		content: 'bad'
	})
	{
		assert false, 'traversal key should fail'
	}
	if _ := s.store(MemoryRecord{
		storage_key: '/leading/slash'
		content: 'bad'
	})
	{
		assert false, 'leading slash key should fail'
	}
	if _ := s.store(MemoryRecord{
		storage_key: 'bad\0key'
		content: 'bad'
	})
	{
		assert false, 'null byte key should fail'
	}

	// Sanitize conversation_id and store msg: prefixed key
	long_conv := 'conv/with spaces!@#' + 'a'.repeat(250)
	key := s.store(MemoryRecord{
		storage_key: 'msg:abc123'
		content: 'hello native memory'
		title: 'Greeting'
		tags: ['greet', 'test']
		conversation_id: long_conv
		record_type: 'message'
		role: 'assistant'
		metadata: {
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
		content: 'no conv'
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
		storage_key: 'k1'
		content: 'first cold record'
		stored_unix: now - 30
		accessed_unix: now - 30
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key: 'k2'
		content: 'second record'
		stored_unix: now - 20
		accessed_unix: now - 20
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key: 'k3'
		content: 'third record'
		stored_unix: now - 10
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

fn test_cleanup_expired() {
	mut s := new_native_memory_store('') or { panic(err) }
	now := time.utc().unix()

	_ := s.store(MemoryRecord{
		storage_key: 'exp_1'
		content: 'expired item'
		stored_unix: now - 100
		ttl_sec: 10
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key: 'live_1'
		content: 'live item'
		stored_unix: now
		ttl_sec: 3600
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
		storage_key: 'doc_bm25'
		content: 'distributed consensus raft leader election protocol'
		title: 'Raft Notes'
		tags: ['systems', 'consensus']
		conversation_id: 'conv_a'
		record_type: 'memory'
		stored_unix: now - 100
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key: 'doc_code'
		content: 'fix error code ERR_QUOTA_9941 in payment_gateway_v2'
		title: 'Incident'
		tags: ['ops']
		conversation_id: 'conv_a'
		record_type: 'message'
		stored_unix: now - 50
	}) or { panic(err) }
	_ := s.store(MemoryRecord{
		storage_key: 'doc_other'
		content: 'go language routines and channels'
		title: 'Go Notes'
		tags: ['lang']
		conversation_id: 'conv_b'
		record_type: 'memory'
		stored_unix: now - 10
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
		tag: 'ops'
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
