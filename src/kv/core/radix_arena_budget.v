module core

fn (rt &RadixTree) live_data_nodes() int {
	live := if rt.nodes.len > rt.free_nodes.len { rt.nodes.len - rt.free_nodes.len } else { 0 }
	overhead := 1 + rt.tenant_roots.len
	return if live > overhead { live - overhead } else { 0 }
}

fn (rt &RadixTree) global_arena_nodes_used(exclude &RadixTree) int {
	mut total := rt.live_data_nodes()
	for _, a in rt.tenant_arenas {
		if voidptr(a) == voidptr(exclude) {
			continue
		}
		n := a.live_data_nodes()
		total = if total > max_int - n { max_int } else { total + n }
	}
	return total
}

fn (mut rt RadixTree) arena_effective_max_nodes(mut a RadixTree) int {
	global_cap := if rt.max_nodes > 0 { rt.max_nodes } else { radix_tree_default_max_nodes }
	other_used := rt.global_arena_nodes_used(a)
	rem := if global_cap > other_used { global_cap - other_used } else { 0 }
	overhead := if a.tenant_roots.len > 0 { 1 + a.tenant_roots.len } else { 2 }
	global_arena_cap := if rem <= max_int - overhead { rem + overhead } else { max_int }
	q := rt.tenant_node_quota
	quota_cap := if q > 0 {
		if q <= max_int - overhead { q + overhead } else { max_int }
	} else {
		global_arena_cap
	}
	return if global_arena_cap < quota_cap { global_arena_cap } else { quota_cap }
}
