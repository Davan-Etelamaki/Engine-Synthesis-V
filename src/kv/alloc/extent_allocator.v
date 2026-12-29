module alloc

// Dual-index O(log N) extent allocator with immediate bidirectional coalescing.
// Maintains two balanced AVL tree indices over a fixed-node arena with free-list
// recycling:
//   1. offset_root: ordered by (slab_idx, offset) for O(log N) predecessor and
//      successor lookup and immediate left+right neighbor coalescing on free.
//   2. size_root:   ordered by (size, slab_idx, offset) for O(log N) best-fit
//      allocation with deterministic lowest-(slab_idx, offset) tie-breaking and
//      automatic remainder splitting.
// Also supports transactional extent reservations and a fail-closed write latch.

pub struct ExtentSpan {
pub:
	slab_idx int
	offset   u64
	size     u64
}

pub struct ExtentReservation {
pub:
	id   u64
	span ExtentSpan
pub mut:
	active    bool
	committed bool
}

pub struct ExtentAllocatorStats {
pub:
	free_extents       int
	free_bytes         u64
	alloc_count        u64
	free_count         u64
	coalesce_merges    u64
	split_count        u64
	active_reserves    int
	may_write          bool
	offset_tree_height int
	size_tree_height   int
}

struct AvlExtentNode {
mut:
	slab_idx int
	offset   u64
	size     u64
	left     int = -1
	right    int = -1
	height   int = 1
	in_use   bool
}

pub struct ExtentAllocator {
pub mut:
	may_write       bool = true
	free_bytes      u64
	free_extents    int
	alloc_count     u64
	free_count      u64
	coalesce_merges u64
	split_count     u64
	next_reserve_id u64 = 1
mut:
	offset_nodes []AvlExtentNode
	offset_free  []int
	offset_root  int = -1
	size_nodes   []AvlExtentNode
	size_free    []int
	size_root    int = -1
	reservations map[u64]ExtentSpan
}

pub fn new_extent_allocator() ExtentAllocator {
	return ExtentAllocator{
		may_write:    true
		offset_nodes: []AvlExtentNode{}
		offset_free:  []int{}
		offset_root:  -1
		size_nodes:   []AvlExtentNode{}
		size_free:    []int{}
		size_root:    -1
		reservations: map[u64]ExtentSpan{}
	}
}

pub fn (mut a ExtentAllocator) reset() {
	a.may_write = true
	a.free_bytes = 0
	a.free_extents = 0
	a.alloc_count = 0
	a.free_count = 0
	a.coalesce_merges = 0
	a.split_count = 0
	a.next_reserve_id = 1
	a.offset_nodes.clear()
	a.offset_free.clear()
	a.offset_root = -1
	a.size_nodes.clear()
	a.size_free.clear()
	a.size_root = -1
	a.reservations = map[u64]ExtentSpan{}
}

// Fail-closed latch called when underlying storage encounters a write error.
fn (mut a ExtentAllocator) latch_write_error() {
	a.may_write = false
}

@[inline]
fn cmp_offset_key(slab_a int, off_a u64, slab_b int, off_b u64) int {
	if slab_a < slab_b {
		return -1
	}
	if slab_a > slab_b {
		return 1
	}
	if off_a < off_b {
		return -1
	}
	if off_a > off_b {
		return 1
	}
	return 0
}

@[inline]
fn cmp_size_key(sz_a u64, slab_a int, off_a u64, sz_b u64, slab_b int, off_b u64) int {
	if sz_a < sz_b {
		return -1
	}
	if sz_a > sz_b {
		return 1
	}
	return cmp_offset_key(slab_a, off_a, slab_b, off_b)
}

@[inline]
fn avl_height(nodes []AvlExtentNode, idx int) int {
	if idx < 0 {
		return 0
	}
	return nodes[idx].height
}

@[inline]
fn avl_update_height(mut nodes []AvlExtentNode, idx int) {
	lh := avl_height(nodes, nodes[idx].left)
	rh := avl_height(nodes, nodes[idx].right)
	nodes[idx].height = 1 + if lh > rh { lh } else { rh }
}

@[inline]
fn avl_balance_factor(nodes []AvlExtentNode, idx int) int {
	if idx < 0 {
		return 0
	}
	return avl_height(nodes, nodes[idx].left) - avl_height(nodes, nodes[idx].right)
}

fn avl_rotate_right(mut nodes []AvlExtentNode, y int) int {
	x := nodes[y].left
	t2 := nodes[x].right
	nodes[x].right = y
	nodes[y].left = t2
	avl_update_height(mut nodes, y)
	avl_update_height(mut nodes, x)
	return x
}

fn avl_rotate_left(mut nodes []AvlExtentNode, x int) int {
	y := nodes[x].right
	t2 := nodes[y].left
	nodes[y].left = x
	nodes[x].right = t2
	avl_update_height(mut nodes, x)
	avl_update_height(mut nodes, y)
	return y
}

fn avl_rebalance(mut nodes []AvlExtentNode, idx int) int {
	avl_update_height(mut nodes, idx)
	bf := avl_balance_factor(nodes, idx)
	if bf > 1 {
		if avl_balance_factor(nodes, nodes[idx].left) < 0 {
			nodes[idx].left = avl_rotate_left(mut nodes, nodes[idx].left)
		}
		return avl_rotate_right(mut nodes, idx)
	}
	if bf < -1 {
		if avl_balance_factor(nodes, nodes[idx].right) > 0 {
			nodes[idx].right = avl_rotate_right(mut nodes, nodes[idx].right)
		}
		return avl_rotate_left(mut nodes, idx)
	}
	return idx
}

fn avl_alloc_node(mut nodes []AvlExtentNode, mut free_list []int, slab_idx int, offset u64, size u64) int {
	if free_list.len > 0 {
		idx := free_list.pop()
		nodes[idx] = AvlExtentNode{
			slab_idx: slab_idx
			offset:   offset
			size:     size
			left:     -1
			right:    -1
			height:   1
			in_use:   true
		}
		return idx
	}
	idx := nodes.len
	nodes << AvlExtentNode{
		slab_idx: slab_idx
		offset:   offset
		size:     size
		left:     -1
		right:    -1
		height:   1
		in_use:   true
	}
	return idx
}

fn avl_release_node(mut nodes []AvlExtentNode, mut free_list []int, idx int) {
	nodes[idx].in_use = false
	nodes[idx].left = -1
	nodes[idx].right = -1
	nodes[idx].height = 0
	free_list << idx
}

fn avl_insert_offset(mut nodes []AvlExtentNode, mut free_list []int, root int, slab_idx int, offset u64, size u64) int {
	if root < 0 {
		return avl_alloc_node(mut nodes, mut free_list, slab_idx, offset, size)
	}
	c := cmp_offset_key(slab_idx, offset, nodes[root].slab_idx, nodes[root].offset)
	if c < 0 {
		new_left := avl_insert_offset(mut nodes, mut free_list, nodes[root].left, slab_idx,
			offset, size)
		nodes[root].left = new_left
	} else if c > 0 {
		new_right := avl_insert_offset(mut nodes, mut free_list, nodes[root].right, slab_idx,
			offset, size)
		nodes[root].right = new_right
	} else {
		nodes[root].size = size
		return root
	}
	return avl_rebalance(mut nodes, root)
}

fn avl_insert_size(mut nodes []AvlExtentNode, mut free_list []int, root int, slab_idx int, offset u64, size u64) int {
	if root < 0 {
		return avl_alloc_node(mut nodes, mut free_list, slab_idx, offset, size)
	}
	c := cmp_size_key(size, slab_idx, offset, nodes[root].size, nodes[root].slab_idx,
		nodes[root].offset)
	if c < 0 {
		new_left := avl_insert_size(mut nodes, mut free_list, nodes[root].left, slab_idx,
			offset, size)
		nodes[root].left = new_left
	} else if c > 0 {
		new_right := avl_insert_size(mut nodes, mut free_list, nodes[root].right, slab_idx,
			offset, size)
		nodes[root].right = new_right
	} else {
		return root
	}
	return avl_rebalance(mut nodes, root)
}

fn avl_min_node(nodes []AvlExtentNode, root int) int {
	mut cur := root
	for cur >= 0 && nodes[cur].left >= 0 {
		cur = nodes[cur].left
	}
	return cur
}

fn avl_delete_offset(mut nodes []AvlExtentNode, mut free_list []int, root int, slab_idx int, offset u64) (int, bool) {
	if root < 0 {
		return -1, false
	}
	c := cmp_offset_key(slab_idx, offset, nodes[root].slab_idx, nodes[root].offset)
	mut deleted := false
	if c < 0 {
		new_l, d := avl_delete_offset(mut nodes, mut free_list, nodes[root].left, slab_idx,
			offset)
		nodes[root].left = new_l
		deleted = d
	} else if c > 0 {
		new_r, d := avl_delete_offset(mut nodes, mut free_list, nodes[root].right, slab_idx,
			offset)
		nodes[root].right = new_r
		deleted = d
	} else {
		deleted = true
		if nodes[root].left < 0 || nodes[root].right < 0 {
			child := if nodes[root].left >= 0 { nodes[root].left } else { nodes[root].right }
			avl_release_node(mut nodes, mut free_list, root)
			return child, true
		}
		succ := avl_min_node(nodes, nodes[root].right)
		s_slab := nodes[succ].slab_idx
		s_off := nodes[succ].offset
		s_sz := nodes[succ].size
		nodes[root].slab_idx = s_slab
		nodes[root].offset = s_off
		nodes[root].size = s_sz
		new_r, _ := avl_delete_offset(mut nodes, mut free_list, nodes[root].right, s_slab,
			s_off)
		nodes[root].right = new_r
	}
	if !deleted {
		return root, false
	}
	return avl_rebalance(mut nodes, root), true
}

fn avl_delete_size(mut nodes []AvlExtentNode, mut free_list []int, root int, slab_idx int, offset u64, size u64) (int, bool) {
	if root < 0 {
		return -1, false
	}
	c := cmp_size_key(size, slab_idx, offset, nodes[root].size, nodes[root].slab_idx,
		nodes[root].offset)
	mut deleted := false
	if c < 0 {
		new_l, d := avl_delete_size(mut nodes, mut free_list, nodes[root].left, slab_idx,
			offset, size)
		nodes[root].left = new_l
		deleted = d
	} else if c > 0 {
		new_r, d := avl_delete_size(mut nodes, mut free_list, nodes[root].right, slab_idx,
			offset, size)
		nodes[root].right = new_r
		deleted = d
	} else {
		deleted = true
		if nodes[root].left < 0 || nodes[root].right < 0 {
			child := if nodes[root].left >= 0 { nodes[root].left } else { nodes[root].right }
			avl_release_node(mut nodes, mut free_list, root)
			return child, true
		}
		succ := avl_min_node(nodes, nodes[root].right)
		s_slab := nodes[succ].slab_idx
		s_off := nodes[succ].offset
		s_sz := nodes[succ].size
		nodes[root].slab_idx = s_slab
		nodes[root].offset = s_off
		nodes[root].size = s_sz
		new_r, _ := avl_delete_size(mut nodes, mut free_list, nodes[root].right, s_slab,
			s_off, s_sz)
		nodes[root].right = new_r
	}
	if !deleted {
		return root, false
	}
	return avl_rebalance(mut nodes, root), true
}

// O(log N) predecessor in offset index: largest key strictly less than (slab_idx, offset).
fn (a &ExtentAllocator) offset_predecessor(slab_idx int, offset u64) ?ExtentSpan {
	mut cur := a.offset_root
	mut best := -1
	for cur >= 0 {
		c := cmp_offset_key(a.offset_nodes[cur].slab_idx, a.offset_nodes[cur].offset,
			slab_idx, offset)
		if c < 0 {
			best = cur
			cur = a.offset_nodes[cur].right
		} else {
			cur = a.offset_nodes[cur].left
		}
	}
	if best < 0 {
		return none
	}
	n := a.offset_nodes[best]
	return ExtentSpan{
		slab_idx: n.slab_idx
		offset:   n.offset
		size:     n.size
	}
}

// O(log N) successor in offset index: smallest key >= (slab_idx, offset).
fn (a &ExtentAllocator) offset_lower_bound(slab_idx int, offset u64) ?ExtentSpan {
	mut cur := a.offset_root
	mut best := -1
	for cur >= 0 {
		c := cmp_offset_key(a.offset_nodes[cur].slab_idx, a.offset_nodes[cur].offset,
			slab_idx, offset)
		if c >= 0 {
			best = cur
			cur = a.offset_nodes[cur].left
		} else {
			cur = a.offset_nodes[cur].right
		}
	}
	if best < 0 {
		return none
	}
	n := a.offset_nodes[best]
	return ExtentSpan{
		slab_idx: n.slab_idx
		offset:   n.offset
		size:     n.size
	}
}

// O(log N) best-fit lookup in size index: smallest extent with size >= need,
// tie-breaking deterministically on lowest (slab_idx, offset).
fn (a &ExtentAllocator) size_lower_bound(need u64) ?ExtentSpan {
	mut cur := a.size_root
	mut best := -1
	for cur >= 0 {
		if a.size_nodes[cur].size >= need {
			best = cur
			cur = a.size_nodes[cur].left
		} else {
			cur = a.size_nodes[cur].right
		}
	}
	if best < 0 {
		return none
	}
	n := a.size_nodes[best]
	return ExtentSpan{
		slab_idx: n.slab_idx
		offset:   n.offset
		size:     n.size
	}
}

fn (mut a ExtentAllocator) insert_both(span ExtentSpan) {
	a.offset_root = avl_insert_offset(mut a.offset_nodes, mut a.offset_free, a.offset_root,
		span.slab_idx, span.offset, span.size)
	a.size_root = avl_insert_size(mut a.size_nodes, mut a.size_free, a.size_root, span.slab_idx,
		span.offset, span.size)
	a.free_extents++
	a.free_bytes += span.size
}

fn (mut a ExtentAllocator) remove_both(span ExtentSpan) bool {
	new_off, d1 := avl_delete_offset(mut a.offset_nodes, mut a.offset_free, a.offset_root,
		span.slab_idx, span.offset)
	a.offset_root = new_off
	new_sz, d2 := avl_delete_size(mut a.size_nodes, mut a.size_free, a.size_root, span.slab_idx,
		span.offset, span.size)
	a.size_root = new_sz
	if d1 && d2 {
		a.free_extents--
		if a.free_bytes >= span.size {
			a.free_bytes -= span.size
		} else {
			a.free_bytes = 0
		}
		return true
	}
	return false
}

// O(log N) free with fail-closed overlap/double-free checks and immediate
// bidirectional (left + right neighbor) coalescing.
pub fn (mut a ExtentAllocator) free_extent(slab_idx int, offset u64, size u64) !ExtentSpan {
	if slab_idx < 0 {
		return error('extent allocator: negative slab_idx ${slab_idx}')
	}
	if size == 0 {
		return error('extent allocator: zero-size extent')
	}
	if offset > u64(0xffffffffffffffff) - size {
		return error('extent allocator: offset+size overflow (${offset} + ${size})')
	}
	mut merged_off := offset
	mut merged_sz := size
	cur_end := offset + size

	// Validate BOTH predecessor and successor before mutating either AVL tree
	// so any overlap error leaves the allocator state transactionally unchanged.
	mut merge_pred := false
	mut pred_span := ExtentSpan{}
	if pred := a.offset_predecessor(slab_idx, offset) {
		if pred.slab_idx == slab_idx {
			pred_end := pred.offset + pred.size
			if pred_end > offset {
				return error('extent allocator: overlapping/double free with predecessor [${pred.offset}, ${pred_end}) vs [${offset}, ${cur_end})')
			}
			if pred_end == offset {
				merge_pred = true
				pred_span = pred
			}
		}
	}

	mut merge_succ := false
	mut succ_span := ExtentSpan{}
	if succ := a.offset_lower_bound(slab_idx, offset) {
		if succ.slab_idx == slab_idx {
			if succ.offset < cur_end {
				return error('extent allocator: overlapping/double free with successor [${offset}, ${cur_end}) vs [${succ.offset}, ${succ.offset + succ.size})')
			}
			if cur_end == succ.offset {
				merge_succ = true
				succ_span = succ
			}
		}
	}

	if merge_pred {
		_ = a.remove_both(pred_span)
		merged_off = pred_span.offset
		merged_sz += pred_span.size
		a.coalesce_merges++
	}
	if merge_succ {
		_ = a.remove_both(succ_span)
		merged_sz += succ_span.size
		a.coalesce_merges++
	}

	merged := ExtentSpan{
		slab_idx: slab_idx
		offset:   merged_off
		size:     merged_sz
	}
	a.insert_both(merged)
	a.free_count++
	return merged
}

// O(log N) best-fit allocation. If the chosen free extent is larger than `need`,
// splits off the trailing remainder and re-inserts it into both indices.
pub fn (mut a ExtentAllocator) alloc_best_fit(need u64) ?ExtentSpan {
	if !a.may_write || need == 0 {
		return none
	}
	cand := a.size_lower_bound(need) or { return none }
	_ = a.remove_both(cand)
	if cand.size > need {
		rem := ExtentSpan{
			slab_idx: cand.slab_idx
			offset:   cand.offset + need
			size:     cand.size - need
		}
		a.insert_both(rem)
		a.split_count++
	}
	a.alloc_count++
	return ExtentSpan{
		slab_idx: cand.slab_idx
		offset:   cand.offset
		size:     need
	}
}

// Transactional reservation: claims a best-fit extent that can either be
// committed or rolled back (automatically coalescing back on abort).
fn (mut a ExtentAllocator) reserve_best_fit(need u64) !ExtentReservation {
	if !a.may_write {
		return error('extent allocator: write latch tripped (may_write=false)')
	}
	if need == 0 {
		return error('extent allocator: cannot reserve zero bytes')
	}
	span := a.alloc_best_fit(need) or {
		return error('extent allocator: no free extent >= ${need} bytes')
	}
	rid := a.next_reserve_id
	a.next_reserve_id++
	a.reservations[rid] = span
	return ExtentReservation{
		id:        rid
		span:      span
		active:    true
		committed: false
	}
}

fn (mut a ExtentAllocator) commit_reservation(mut res ExtentReservation) ! {
	if !res.active || res.committed || res.id !in a.reservations {
		return error('extent allocator: reservation ${res.id} is not active')
	}
	a.reservations.delete(res.id)
	res.active = false
	res.committed = true
}

fn (mut a ExtentAllocator) abort_reservation(mut res ExtentReservation) !ExtentSpan {
	if !res.active || res.committed || res.id !in a.reservations {
		return error('extent allocator: reservation ${res.id} is not active')
	}
	span := a.reservations[res.id]
	a.reservations.delete(res.id)
	res.active = false
	return a.free_extent(span.slab_idx, span.offset, span.size)!
}

fn (a &ExtentAllocator) collect_offset_inorder(idx int, mut out []ExtentSpan) {
	if idx < 0 {
		return
	}
	a.collect_offset_inorder(a.offset_nodes[idx].left, mut out)
	out << ExtentSpan{
		slab_idx: a.offset_nodes[idx].slab_idx
		offset:   a.offset_nodes[idx].offset
		size:     a.offset_nodes[idx].size
	}
	a.collect_offset_inorder(a.offset_nodes[idx].right, mut out)
}

pub fn (a &ExtentAllocator) list_free_extents_by_offset() []ExtentSpan {
	mut out := []ExtentSpan{cap: a.free_extents}
	a.collect_offset_inorder(a.offset_root, mut out)
	return out
}

fn (a &ExtentAllocator) stats() ExtentAllocatorStats {
	return ExtentAllocatorStats{
		free_extents:       a.free_extents
		free_bytes:         a.free_bytes
		alloc_count:        a.alloc_count
		free_count:         a.free_count
		coalesce_merges:    a.coalesce_merges
		split_count:        a.split_count
		active_reserves:    a.reservations.len
		may_write:          a.may_write
		offset_tree_height: avl_height(a.offset_nodes, a.offset_root)
		size_tree_height:   avl_height(a.size_nodes, a.size_root)
	}
}
