module server

import sync
import time
import tokenizer

const resp_store_default_ttl_sec = i64(86400)
const resp_store_default_max_bytes = 64 * 1024 * 1024

pub struct StoredResponse {
pub:
	id                   string
	created_at           i64
	model                string
	status               string
	incomplete_reason    string
	messages             []tokenizer.ChatMessage
	media                []MediaAttachment
	output_json          string
	output_text          string
	usage_json           string
	input_tokens         int
	output_tokens        int
	instructions         string
	previous_response_id string
	stored               bool
}

@[heap]
pub struct ResponseStateStore {
pub mut:
	mu          sync.Mutex
	entries     map[string]StoredResponse
	order       []string
	max_entries int = 2048
	max_bytes   int = resp_store_default_max_bytes
	ttl_sec     i64 = resp_store_default_ttl_sec
	total_bytes int
}

pub fn new_response_state_store() &ResponseStateStore {
	return &ResponseStateStore{
		entries:     map[string]StoredResponse{}
		order:       []string{}
		max_entries: 2048
		max_bytes:   resp_store_default_max_bytes
		ttl_sec:     resp_store_default_ttl_sec
	}
}

fn (mut s ResponseStateStore) evict_unlocked(now_sec i64) {
	ttl := if s.ttl_sec > 0 { s.ttl_sec } else { resp_store_default_ttl_sec }
	for s.order.len > 0 {
		oldest := s.order[0]
		if rec := s.entries[oldest] {
			if rec.created_at > 0 && now_sec - rec.created_at >= ttl {
				s.order.delete(0)
				s.total_bytes -= estimate_stored_response_bytes(rec)
				if s.total_bytes < 0 {
					s.total_bytes = 0
				}
				s.entries.delete(oldest)
				continue
			}
		} else {
			s.order.delete(0)
			continue
		}
		break
	}
	limit := if s.max_entries > 0 { s.max_entries } else { 2048 }
	max_b := if s.max_bytes > 0 { s.max_bytes } else { resp_store_default_max_bytes }
	for s.order.len > limit || (s.total_bytes > max_b && s.order.len > 1) {
		oldest := s.order[0]
		s.order.delete(0)
		if old := s.entries[oldest] {
			s.total_bytes -= estimate_stored_response_bytes(old)
			if s.total_bytes < 0 {
				s.total_bytes = 0
			}
			s.entries.delete(oldest)
		}
	}
}

pub fn (mut s ResponseStateStore) put(rec StoredResponse) {
	if rec.id.len == 0 {
		return
	}
	now_sec := time.now().unix()
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	if old := s.entries[rec.id] {
		s.total_bytes -= estimate_stored_response_bytes(old)
		if s.total_bytes < 0 {
			s.total_bytes = 0
		}
		for i, k in s.order {
			if k == rec.id {
				s.order.delete(i)
				break
			}
		}
	}
	s.entries[rec.id] = rec
	s.order << rec.id
	s.total_bytes += estimate_stored_response_bytes(rec)
	s.evict_unlocked(now_sec)
}

pub fn (mut s ResponseStateStore) get(id string) ?StoredResponse {
	if id.len == 0 {
		return none
	}
	now_sec := time.now().unix()
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	s.evict_unlocked(now_sec)
	rec := s.entries[id] or { return none }
	ttl := if s.ttl_sec > 0 { s.ttl_sec } else { resp_store_default_ttl_sec }
	if rec.created_at > 0 && now_sec - rec.created_at >= ttl {
		s.total_bytes -= estimate_stored_response_bytes(rec)
		if s.total_bytes < 0 {
			s.total_bytes = 0
		}
		s.entries.delete(id)
		for i, k in s.order {
			if k == id {
				s.order.delete(i)
				break
			}
		}
		return none
	}
	return rec
}

pub fn (mut s ResponseStateStore) delete(id string) bool {
	if id.len == 0 {
		return false
	}
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	old := s.entries[id] or { return false }
	s.total_bytes -= estimate_stored_response_bytes(old)
	if s.total_bytes < 0 {
		s.total_bytes = 0
	}
	s.entries.delete(id)
	for i, k in s.order {
		if k == id {
			s.order.delete(i)
			break
		}
	}
	return true
}
