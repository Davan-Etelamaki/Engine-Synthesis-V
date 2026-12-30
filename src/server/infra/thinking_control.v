module infra

import crypto.sha256
import encoding.binary
import net.http
import strings
import sync
import sync.stdatomic
import x.json2

const default_think_answer_reserve = 256
pub const default_think_close_headroom = 16
const max_think_close_headroom = 16
const min_think_answer_floor = 64
pub const default_answer_now_max_entries = 4096
pub const default_branch_memo_cap = 512

// compute_effective_thinking_budget clamps a requested thinking token budget against
// `max_tokens`, reserving `min(reserve, max(64, max_tokens / 3))` tokens for the final
// answer plus `close_tag_headroom` (capped at 16) so reasoning models never exhaust
// `max_tokens` before emitting `</think>`.
pub fn compute_effective_thinking_budget(budget int, max_tokens int, explicit_reserve int, close_tag_headroom int) int {
	if budget <= 0 || max_tokens <= 0 {
		return budget
	}
	reserve := if explicit_reserve > 0 { explicit_reserve } else { default_think_answer_reserve }
	floor_res := int_max(max_tokens / 3, min_think_answer_floor)
	ans_reserve := int_min(reserve, floor_res)
	headroom := int_min(int_max(close_tag_headroom, 0), max_think_close_headroom)
	avail := int_max(max_tokens - ans_reserve - headroom, 0)
	return int_min(budget, avail)
}

// AnswerNowRegistry tracks in-flight reasoning requests by `request_id` and records
// live `POST /v1/answer_now` control signals instructing the decode loop to close
// `</think>` on the next step. Bounded FIFO eviction prevents unbounded growth.
@[heap]
pub struct AnswerNowRegistry {
pub mut:
	max_entries int = default_answer_now_max_entries
mut:
	mu            sync.Mutex
	active        map[string]bool
	order         []string
	order_head    int
	order_pos     map[string]int
	signals_total i64
}

pub fn new_answer_now_registry(max_entries int) &AnswerNowRegistry {
	cap := if max_entries > 0 { max_entries } else { default_answer_now_max_entries }
	return &AnswerNowRegistry{
		active:      map[string]bool{}
		order:       []string{cap: if cap < 64 { cap } else { 64 }}
		order_pos:   map[string]int{}
		max_entries: cap
	}
}

fn (mut r AnswerNowRegistry) compact_order_unlocked() {
	if r.active.len == 0 {
		r.order.clear()
		r.order_pos.clear()
		r.order_head = 0
		return
	}
	if r.order_head == 0 {
		return
	}
	if r.order_head < 64 && r.order_head * 2 < r.order.len {
		return
	}
	r.compact_order_force_unlocked()
}

fn (mut r AnswerNowRegistry) compact_order_force_unlocked() {
	mut compacted := []string{cap: r.active.len}
	mut new_pos := map[string]int{}
	for i := r.order_head; i < r.order.len; i++ {
		k := r.order[i]
		if k.len > 0 && k in r.active {
			new_pos[k] = compacted.len
			compacted << k
		}
	}
	if compacted.len == 0 {
		r.order.clear()
	} else {
		r.order = compacted
	}
	r.order_pos = new_pos
	r.order_head = 0
}

pub fn (mut r AnswerNowRegistry) register(request_id string) bool {
	id := request_id.trim_space()
	if id.len == 0 {
		return false
	}
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	if id in r.active {
		return true
	}
	limit := if r.max_entries > 0 { r.max_entries } else { default_answer_now_max_entries }
	for r.active.len >= limit && r.order_head < r.order.len {
		evict_id := r.order[r.order_head]
		r.order[r.order_head] = ''
		r.order_head++
		if evict_id.len == 0 {
			continue
		}
		r.order_pos.delete(evict_id)
		r.active.delete(evict_id)
	}
	if i64(r.order.len) >= i64(limit) * 2 {
		r.compact_order_force_unlocked()
	}
	r.active[id] = false
	r.order_pos[id] = r.order.len
	r.order << id
	r.compact_order_unlocked()
	return true
}

pub fn (mut r AnswerNowRegistry) signal(request_id string) bool {
	id := request_id.trim_space()
	if id.len == 0 {
		return false
	}
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	if id !in r.active {
		return false
	}
	r.active[id] = true
	stdatomic.add_i64(&r.signals_total, 1)
	return true
}

pub fn (mut r AnswerNowRegistry) consume_signal(request_id string) bool {
	if request_id.len == 0 {
		return false
	}
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	signaled := r.active[request_id] or { return false }
	if !signaled {
		return false
	}
	r.active[request_id] = false
	return true
}

pub fn (mut r AnswerNowRegistry) unregister(request_id string) {
	id := request_id.trim_space()
	if id.len == 0 {
		return
	}
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	if id !in r.active {
		return
	}
	r.active.delete(id)
	if idx := r.order_pos[id] {
		if idx >= r.order_head && idx < r.order.len {
			r.order[idx] = ''
		}
		r.order_pos.delete(id)
	}
	r.compact_order_unlocked()
}

pub fn (mut r AnswerNowRegistry) active_count() int {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	return r.active.len
}

pub fn (r &AnswerNowRegistry) total_signals() u64 {
	return u64(stdatomic.load_i64(&r.signals_total))
}

pub fn (mut infra_st ServerInfraState) handle_answer_now(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/answer_now', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	req_id := if v := m['request_id'] {
		if v is json2.Null { '' } else { v.str().trim_space() }
	} else {
		''
	}
	if req_id.len == 0 {
		return err_resp(.bad_request, 'Missing required field: request_id', 'missing_request_id')
	}
	if infra_st.answer_now == unsafe { nil } || !infra_st.answer_now.signal(req_id) {
		return err_resp(.not_found, 'Active reasoning request not found', 'request_not_found')
	}
	return json_resp(.ok, '{"ok":true,"request_id":${jstr(req_id)},"signaled":true,"active_count":${infra_st.answer_now.active_count()},"signals_total":${infra_st.answer_now.total_signals()}}')
}

// Digest128 holds a 128-bit digest split into two big-endian u64 halves.
pub struct Digest128 {
pub:
	hi u64
	lo u64
}

pub fn (d Digest128) hex() string {
	return '${d.hi:016x}${d.lo:016x}'
}

pub fn compute_digest128(data []u8) Digest128 {
	sum := sha256.sum256(data)
	return Digest128{
		hi: binary.big_endian_u64(sum[0..8])
		lo: binary.big_endian_u64(sum[8..16])
	}
}

pub fn compute_digest128_parts(parts []string) Digest128 {
	mut sb := strings.new_builder(256)
	for p in parts {
		sb.write_string('${p.len}:')
		sb.write_string(p)
		sb.write_u8(0)
	}
	return compute_digest128(sb.str().bytes())
}

pub struct BranchReadoutValue {
pub:
	payload       string
	input_tokens  int
	output_tokens int
}

pub struct BranchReadoutStats {
pub:
	hits      u64
	misses    u64
	evictions u64
	size      int
}

struct BranchMemoNode {
mut:
	key_hex string
	digest  Digest128
	val     BranchReadoutValue
	prev    int = -1
	next    int = -1
}

// BranchReadoutMemo is a bounded O(1) LRU cache keyed by 128-bit digest for
// deterministic greedy branched readout queries, with atomic hit/miss/eviction counters.
@[heap]
pub struct BranchReadoutMemo {
pub mut:
	cap int = default_branch_memo_cap
mut:
	mu        sync.Mutex
	index     map[string]int
	nodes     []BranchMemoNode
	free_list []int
	head      int = -1
	tail      int = -1
	hits      i64
	misses    i64
	evictions i64
}

pub fn new_branch_readout_memo(cap int) &BranchReadoutMemo {
	c := if cap > 0 { cap } else { default_branch_memo_cap }
	return &BranchReadoutMemo{
		cap:   c
		index: map[string]int{}
		nodes: []BranchMemoNode{cap: if c < 64 { c } else { 64 }}
	}
}

fn (mut m BranchReadoutMemo) detach_node(idx int) {
	prev_i := m.nodes[idx].prev
	next_i := m.nodes[idx].next
	if prev_i >= 0 {
		m.nodes[prev_i].next = next_i
	} else {
		m.head = next_i
	}
	if next_i >= 0 {
		m.nodes[next_i].prev = prev_i
	} else {
		m.tail = prev_i
	}
	m.nodes[idx].prev = -1
	m.nodes[idx].next = -1
}

fn (mut m BranchReadoutMemo) push_front(idx int) {
	m.nodes[idx].prev = -1
	m.nodes[idx].next = m.head
	if m.head >= 0 {
		m.nodes[m.head].prev = idx
	} else {
		m.tail = idx
	}
	m.head = idx
}

pub fn (mut m BranchReadoutMemo) get(key Digest128) ?BranchReadoutValue {
	khex := key.hex()
	m.mu.@lock()
	defer {
		m.mu.unlock()
	}
	idx := m.index[khex] or {
		stdatomic.add_i64(&m.misses, 1)
		return none
	}
	if idx != m.head {
		m.detach_node(idx)
		m.push_front(idx)
	}
	stdatomic.add_i64(&m.hits, 1)
	return m.nodes[idx].val
}

pub fn (mut m BranchReadoutMemo) put(key Digest128, val BranchReadoutValue) {
	khex := key.hex()
	m.mu.@lock()
	defer {
		m.mu.unlock()
	}
	if idx := m.index[khex] {
		m.nodes[idx].val = val
		if idx != m.head {
			m.detach_node(idx)
			m.push_front(idx)
		}
		return
	}
	mut slot := -1
	if m.index.len >= m.cap && m.tail >= 0 {
		slot = m.tail
		evict_key := m.nodes[slot].key_hex
		m.detach_node(slot)
		m.index.delete(evict_key)
		stdatomic.add_i64(&m.evictions, 1)
	} else if m.free_list.len > 0 {
		slot = m.free_list.pop()
	} else {
		slot = m.nodes.len
		m.nodes << BranchMemoNode{}
	}
	m.nodes[slot] = BranchMemoNode{
		key_hex: khex
		digest:  key
		val:     val
		prev:    -1
		next:    -1
	}
	m.index[khex] = slot
	m.push_front(slot)
}

pub fn (mut m BranchReadoutMemo) clear() {
	m.mu.@lock()
	defer {
		m.mu.unlock()
	}
	m.index.clear()
	m.nodes.clear()
	m.free_list.clear()
	m.head = -1
	m.tail = -1
}

pub fn (mut m BranchReadoutMemo) stats() BranchReadoutStats {
	m.mu.@lock()
	sz := m.index.len
	m.mu.unlock()
	return BranchReadoutStats{
		hits:      u64(stdatomic.load_i64(&m.hits))
		misses:    u64(stdatomic.load_i64(&m.misses))
		evictions: u64(stdatomic.load_i64(&m.evictions))
		size:      sz
	}
}
