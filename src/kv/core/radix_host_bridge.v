module core

import crypto.sha256
import encoding.binary
import kv.alloc
import kv.codecs

// Bridge helpers connecting kv.alloc pools/queues with kv.core.RadixTree
// without introducing an alloc -> core dependency cycle.

pub struct ColdPrefixFramePayload {
pub:
	header          codecs.RadixFrameHeader
	kv_bytes        []u8
	index_bytes     []u8
	recurrent_bytes []u8
}

fn compute_cold_frame_payload_sha256(kv_bytes []u8, index_bytes []u8, recurrent_bytes []u8) [32]u8 {
	mut h := sha256.new()
	h.write('esv-cold-frame-v1\x00'.bytes()) or { panic('cold frame sha256 domain failed: ${err}') }
	mut lens := []u8{len: 24}
	binary.little_endian_put_u64(mut lens[0..8], u64(kv_bytes.len))
	binary.little_endian_put_u64(mut lens[8..16], u64(index_bytes.len))
	binary.little_endian_put_u64(mut lens[16..24], u64(recurrent_bytes.len))
	h.write(lens) or { panic('cold frame sha256 len write failed: ${err}') }
	if kv_bytes.len > 0 {
		h.write(kv_bytes) or { panic('cold frame sha256 kv write failed: ${err}') }
	}
	if index_bytes.len > 0 {
		h.write(index_bytes) or { panic('cold frame sha256 idx write failed: ${err}') }
	}
	if recurrent_bytes.len > 0 {
		h.write(recurrent_bytes) or { panic('cold frame sha256 rec write failed: ${err}') }
	}
	digest := h.sum([]u8{})
	mut out := [32]u8{}
	for i := 0; i < 32 && i < digest.len; i++ {
		out[i] = digest[i]
	}
	return out
}

// put_radix_cold_frame serializes a 160-byte SHA-256-bound cold-node frame header
// together with its KV, index, and recurrent payloads into alloc.HostChatsPool.
pub fn put_radix_cold_frame(mut pool alloc.HostChatsPool, chat_id string, rt &RadixTree, node_idx int, page_tokens u32, kv_bytes []u8, index_bytes []u8, recurrent_bytes []u8) ! {
	payload_sha := compute_cold_frame_payload_sha256(kv_bytes, index_bytes, recurrent_bytes)
	hdr := rt.export_node_frame_header(node_idx, page_tokens, u64(kv_bytes.len),
		u64(index_bytes.len), u64(recurrent_bytes.len), payload_sha)!
	hdr_len := codecs.radix_frame_header_bytes
	mut packed_state := []u8{len: hdr_len + kv_bytes.len + recurrent_bytes.len}
	for i := 0; i < hdr_len; i++ {
		packed_state[i] = hdr[i]
	}
	if kv_bytes.len > 0 {
		copy(mut packed_state[hdr_len..], kv_bytes)
	}
	if recurrent_bytes.len > 0 {
		rec_off := hdr_len + kv_bytes.len
		copy(mut packed_state[rec_off..], recurrent_bytes)
	}
	pool.put_chat(chat_id, packed_state, index_bytes)!
}

// get_radix_cold_frame restores and verifies a 160-byte cold-node frame against
// rt's live node key chain and payload SHA-256 digest (fail-closed on any tampering).
pub fn get_radix_cold_frame(mut pool alloc.HostChatsPool, chat_id string, rt &RadixTree, node_idx int) !ColdPrefixFramePayload {
	snap := pool.chats[chat_id] or {
		pool.misses++
		return error('get_radix_cold_frame: missing chat_id ${chat_id}')
	}
	hdr_len := codecs.radix_frame_header_bytes
	if snap.gdn_state_bytes.len < hdr_len {
		return error('get_radix_cold_frame: short cold frame (${snap.gdn_state_bytes.len} < ${hdr_len})')
	}
	hdr := rt.validate_node_frame_header(node_idx, snap.gdn_state_bytes[..hdr_len])!
	state_body := snap.gdn_state_bytes.len - hdr_len
	if hdr.kv_bytes > u64(state_body) || hdr.recurrent_bytes != u64(state_body) - hdr.kv_bytes {
		return error('get_radix_cold_frame: state payload length mismatch for chat_id ${chat_id}')
	}
	if hdr.index_bytes != u64(snap.indexer_bytes.len) {
		return error('get_radix_cold_frame: index payload length mismatch for chat_id ${chat_id}')
	}
	kv_end := hdr_len + int(hdr.kv_bytes)
	kv_out := snap.gdn_state_bytes[hdr_len..kv_end].clone()
	rec_out := snap.gdn_state_bytes[kv_end..].clone()
	idx_out := snap.indexer_bytes.clone()
	got_sha := compute_cold_frame_payload_sha256(kv_out, idx_out, rec_out)
	if got_sha != hdr.payload_sha256 {
		return error('get_radix_cold_frame: payload SHA-256 mismatch for chat_id ${chat_id}')
	}
	pool.tick++
	pool.hits++
	pool.chats[chat_id] = alloc.ChatStateSnapshot{
		...snap
		last_access: pool.tick
	}
	return ColdPrefixFramePayload{
		header:          hdr
		kv_bytes:        kv_out
		index_bytes:     idx_out
		recurrent_bytes: rec_out
	}
}

// drain_post_done_copies executes deferred host checkpoint copies AFTER [DONE]
// has been flushed to the client, populating both HostChatsPool and RadixTree.
pub fn drain_post_done_copies(mut q alloc.DeferredDoneCopyQueue, mut pool alloc.HostChatsPool, mut rt RadixTree, page_size int) int {
	pending := q.drain_pending()
	if pending.len == 0 {
		return 0
	}
	mut committed := 0
	for item in pending {
		if page_size > 0 && item.full_tokens.len >= page_size && item.page_ids.len > 0 {
			mut valid_pids := true
			for pid in item.page_ids {
				if pid < 0 {
					valid_pids = false
					break
				}
			}
			if valid_pids {
				rt.insert_prefix(item.full_tokens, item.page_ids, page_size)
			}
		}
		if item.gdn_state_bytes.len > 0 || item.indexer_bytes.len > 0 {
			mut stored := false
			if page_size > 0 && item.full_tokens.len >= page_size {
				matched := rt.match_prefix_vram_only(item.full_tokens, page_size)
				if matched.last_node_idx > 0 {
					put_radix_cold_frame(mut pool, item.chat_id, &rt, matched.last_node_idx,
						u32(page_size), []u8{}, item.indexer_bytes, item.gdn_state_bytes) or {
						eprintln('[radix_host_bridge] WARN: drain_post_done_copies put_radix_cold_frame failed for ${item.chat_id}: ${err}')
						continue
					}
					stored = true
				}
			}
			if !stored {
				pool.put_chat(item.chat_id, item.gdn_state_bytes, item.indexer_bytes) or {
					eprintln('[radix_host_bridge] WARN: drain_post_done_copies put_chat failed for ${item.chat_id}: ${err}')
					continue
				}
			}
			q.bytes_copied += u64(item.gdn_state_bytes.len) + u64(item.indexer_bytes.len)
		}
		q.committed_count++
		committed++
	}
	return committed
}
