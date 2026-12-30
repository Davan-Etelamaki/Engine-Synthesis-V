module infra

import sync
import time
import tokenizer

pub const resp_store_default_ttl_sec = i64(86400)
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
	owner_key_hash       string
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
mut:
	order_head int
	order_pos  map[string]int
}

pub fn estimate_stored_response_bytes(rec &StoredResponse) int {
	mut sz := rec.id.len + rec.model.len + rec.status.len + rec.incomplete_reason.len +
		rec.output_json.len + rec.output_text.len + rec.usage_json.len + rec.instructions.len +
		rec.previous_response_id.len + rec.owner_key_hash.len + 256
	for m in rec.messages {
		sz += m.role.len + m.content.len + m.reasoning_content.len + m.tool_call_id.len + m.name.len + 64
		for tc in m.tool_calls {
			sz += tc.id.len + tc.name.len + tc.arguments.len + 32
		}
	}
	for att in rec.media {
		sz += att.kind.len + att.url.len + att.detail.len + 32
		for fu in att.frame_urls {
			sz += fu.len + 16
		}
	}
	return sz
}

pub fn new_response_state_store() &ResponseStateStore {
	return &ResponseStateStore{
		entries:     map[string]StoredResponse{}
		order:       []string{}
		order_pos:   map[string]int{}
		max_entries: 2048
		max_bytes:   resp_store_default_max_bytes
		ttl_sec:     resp_store_default_ttl_sec
	}
}

fn (mut s ResponseStateStore) compact_order_unlocked() {
	if s.order_head == 0 {
		return
	}
	if s.order_head < 64 && s.order_head * 2 < s.order.len {
		return
	}
	s.compact_order_force_unlocked()
}

fn (mut s ResponseStateStore) compact_order_force_unlocked() {
	mut compacted := []string{cap: s.order.len - s.order_head}
	mut new_pos := map[string]int{}
	for i := s.order_head; i < s.order.len; i++ {
		k := s.order[i]
		if k.len > 0 && k in s.entries {
			new_pos[k] = compacted.len
			compacted << k
		}
	}
	if compacted.len == 0 {
		s.order.clear()
	} else {
		s.order = compacted
	}
	s.order_pos = new_pos
	s.order_head = 0
}

fn (mut s ResponseStateStore) remove_order_unlocked(id string) {
	if idx := s.order_pos[id] {
		if idx >= s.order_head && idx < s.order.len {
			s.order[idx] = ''
		}
		s.order_pos.delete(id)
	}
}

fn (mut s ResponseStateStore) evict_unlocked(now_sec i64) {
	ttl := if s.ttl_sec > 0 { s.ttl_sec } else { resp_store_default_ttl_sec }
	for s.order_head < s.order.len {
		oldest := s.order[s.order_head]
		if oldest.len == 0 {
			s.order_head++
			continue
		}
		if rec := s.entries[oldest] {
			if rec.created_at > 0 && now_sec - rec.created_at >= ttl {
				s.order_head++
				s.order_pos.delete(oldest)
				s.total_bytes -= estimate_stored_response_bytes(&rec)
				if s.total_bytes < 0 {
					s.total_bytes = 0
				}
				s.entries.delete(oldest)
				continue
			}
		} else {
			s.order_head++
			s.order_pos.delete(oldest)
			continue
		}
		break
	}
	if s.max_entries <= 0 {
		s.max_entries = 2048
	}
	limit := s.max_entries
	max_b := if s.max_bytes > 0 { s.max_bytes } else { resp_store_default_max_bytes }
	for s.entries.len > limit || (s.total_bytes > max_b && s.entries.len > 0) {
		if s.order_head >= s.order.len {
			break
		}
		oldest := s.order[s.order_head]
		s.order_head++
		if oldest.len == 0 {
			continue
		}
		s.order_pos.delete(oldest)
		if old := s.entries[oldest] {
			s.total_bytes -= estimate_stored_response_bytes(&old)
			if s.total_bytes < 0 {
				s.total_bytes = 0
			}
			s.entries.delete(oldest)
		}
	}
	s.compact_order_unlocked()
}

pub fn (mut s ResponseStateStore) put(rec &StoredResponse) {
	if rec.id.len == 0 {
		return
	}
	now_sec := time.now().unix()
	eff_rec := if rec.created_at <= 0 {
		StoredResponse{
			...(*rec)
			created_at: now_sec
		}
	} else {
		*rec
	}
	rec_bytes := estimate_stored_response_bytes(&eff_rec)
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	max_b := if s.max_bytes > 0 { s.max_bytes } else { resp_store_default_max_bytes }
	if rec_bytes > max_b {
		if old := s.entries[eff_rec.id] {
			s.total_bytes -= estimate_stored_response_bytes(&old)
			if s.total_bytes < 0 {
				s.total_bytes = 0
			}
			s.entries.delete(eff_rec.id)
			s.remove_order_unlocked(eff_rec.id)
		}
		eprintln('[response_store] warn=entry_exceeds_max_bytes id=${eff_rec.id} bytes=${rec_bytes} max_bytes=${max_b}')
		return
	}
	if old := s.entries[eff_rec.id] {
		s.total_bytes -= estimate_stored_response_bytes(&old)
		if s.total_bytes < 0 {
			s.total_bytes = 0
		}
		s.remove_order_unlocked(eff_rec.id)
	}
	s.entries[eff_rec.id] = eff_rec
	s.total_bytes += rec_bytes
	if s.max_entries <= 0 {
		s.max_entries = 2048
	}
	limit := s.max_entries
	if s.order.len >= limit * 2 {
		s.compact_order_force_unlocked()
	}
	s.order_pos[eff_rec.id] = s.order.len
	s.order << eff_rec.id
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
		s.total_bytes -= estimate_stored_response_bytes(&rec)
		if s.total_bytes < 0 {
			s.total_bytes = 0
		}
		s.entries.delete(id)
		s.remove_order_unlocked(id)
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
	s.total_bytes -= estimate_stored_response_bytes(&old)
	if s.total_bytes < 0 {
		s.total_bytes = 0
	}
	s.entries.delete(id)
	s.remove_order_unlocked(id)
	return true
}

pub fn (mut s ResponseStateStore) evict_expired() int {
	now_sec := time.now().unix()
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	before := s.entries.len
	s.evict_unlocked(now_sec)
	return if before > s.entries.len { before - s.entries.len } else { 0 }
}
