module server

import json2
import kv
import os
import scheduler

#include <unistd.h>

fn C.fsync(fd int) int

fn write_slot_manifest_atomic(slot_file string, manifest string) ! {
	tmp_path := '${slot_file}.tmp'
	mut f := os.create(tmp_path)!
	f.write_string(manifest) or {
		f.close()
		os.rm(tmp_path) or {}
		return err
	}
	f.flush()
	if C.fsync(f.fd) != 0 {
		f.close()
		os.rm(tmp_path) or {}
		return error('fsync failed for ${tmp_path}')
	}
	f.close()
	os.mv(tmp_path, slot_file) or {
		os.rm(tmp_path) or {}
		return err
	}
}

fn capture_gdn_milestone_for_slot(mut sched_ref scheduler.Scheduler, gdn_slot int, num_toks int, job_idx int) !int {
	if snap_fn := sched_ref.on_snapshot_milestone {
		ckpt_id := sched_ref.next_ckpt_id
		sched_ref.next_ckpt_id++
		mut slab := sched_ref.gdn_milestones.alloc_slot(ckpt_id, num_toks, []i64{}, 0) or {
			return error('failed to allocate GDN milestone slab for slot ${gdn_slot}')
		}
		if sched_ref.gdn_milestones.last_evicted_ckpt >= 0
			&& !sched_ref.gdn_milestones.contains(sched_ref.gdn_milestones.last_evicted_ckpt) {
			sched_ref.radix_tree.clear_gdn_checkpoint(sched_ref.gdn_milestones.last_evicted_ckpt)
		}
		hist, plen := snap_fn(gdn_slot, slab.gdn_ptr, slab.ple_ptr) or {
			sched_ref.gdn_milestones.evict_slot(ckpt_id)
			return error('failed to capture GDN milestone for slot ${gdn_slot}: ${err.msg()}')
		}
		slab.slot_id_hist = hist
		slab.photon_coarse_len = plen
		return ckpt_id
	}
	mut matched_idx := -1
	if job_idx >= 0 && job_idx < sched_ref.jobs.len && sched_ref.jobs[job_idx].gdn_slot == gdn_slot {
		matched_idx = job_idx
	} else {
		for idx, j in sched_ref.jobs {
			if j.gdn_slot == gdn_slot && !j.finished && !j.cancelled && !j.faulted {
				matched_idx = idx
				break
			}
		}
	}
	if matched_idx >= 0 {
		j := sched_ref.jobs[matched_idx]
		if j.gdn_state.conv_state.len > 0 || j.gdn_state.ssm_state.len > 0 {
			mut slot_for_save := j.gdn_state
			if num_toks > 0 {
				slot_for_save.base_seq_pos = num_toks
			}
			if sched_ref.next_ckpt_id > sched_ref.gdn_milestones.next_ckpt_id {
				sched_ref.gdn_milestones.next_ckpt_id = sched_ref.next_ckpt_id
			}
			ms_id := sched_ref.gdn_milestones.save_slot(&slot_for_save)
			if ms_id >= 0 {
				sched_ref.next_ckpt_id = ms_id + 1
			}
			return ms_id
		}
	}
	return error('cannot capture GDN milestone for slot ${gdn_slot}: no snapshot hook or host GDN state available')
}

struct SlotSaveMeta {
	snapshot_id int
	filename    string
	num_toks    int
	gdn_slot    int
	page_count  int
	page_hashes []string
}

fn encode_slot_save_meta(m SlotSaveMeta) string {
	mut h_arr := []string{cap: m.page_hashes.len}
	for hs in m.page_hashes {
		h_arr << jstr(hs)
	}
	return '{"snapshot_id":${m.snapshot_id},"filename":${jstr(m.filename)},"num_toks":${m.num_toks},"gdn_slot":${m.gdn_slot},"page_count":${m.page_count},"page_hashes":[${h_arr.join(',')}]}'
}

fn decode_slot_save_meta(raw string) ?SlotSaveMeta {
	if raw.len == 0 {
		return none
	}
	m := decode_json_object(raw) or {
		eprintln('[server] warn=slot_meta_json_decode_failed len=${raw.len}')
		return none
	}
	mut hashes := []string{}
	if hv := m['page_hashes'] {
		if hv is []json2.Any {
			for item in hv.as_array() {
				hashes << item.str()
			}
		}
	}
	return SlotSaveMeta{
		snapshot_id: (m['snapshot_id'] or { json2.Any(0) }).int()
		filename:    (m['filename'] or { json2.Any('') }).str()
		num_toks:    (m['num_toks'] or { json2.Any(0) }).int()
		gdn_slot:    (m['gdn_slot'] or { json2.Any(-1) }).int()
		page_count:  (m['page_count'] or { json2.Any(0) }).int()
		page_hashes: hashes
	}
}

fn sanitize_slot_filename(raw string, sid int) !string {
	t := raw.trim_space()
	if t.len == 0 {
		return 'slot_${sid}.json'
	}
	if t.len > 128 {
		return error('invalid slot filename: exceeds 128 characters')
	}
	c0 := t[0]
	if !((c0 >= `A` && c0 <= `Z`) || (c0 >= `a` && c0 <= `z`) || (c0 >= `0` && c0 <= `9`)) {
		return error('invalid slot filename: must start with ASCII alphanumeric character')
	}
	for ch in t.bytes() {
		ok := (ch >= `A` && ch <= `Z`) || (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`)
			|| ch == `.` || ch == `_` || ch == `-`
		if !ok {
			return error('invalid slot filename: disallowed character (only [A-Za-z0-9._-])')
		}
	}
	if t.contains('..') {
		return error('invalid slot filename: traversal sequence not allowed')
	}
	return t
}

fn slot_path_confined(save_dir string, fname string) !string {
	if save_dir.len == 0 || os.is_link(save_dir) {
		return error('slot save directory is unavailable or a symlink')
	}
	full := os.join_path(save_dir, fname)
	if os.is_link(full) {
		return error('slot file must not be a symlink')
	}
	if os.exists(full) && !os.is_file(full) {
		return error('slot file path is not a regular file')
	}
	if os.exists(save_dir) {
		real_dir := os.real_path(save_dir).trim_right(os.path_separator)
		real_parent := os.real_path(os.dir(full)).trim_right(os.path_separator)
		if real_dir.len == 0 || real_parent != real_dir {
			return error('slot file escapes save directory')
		}
	}
	return full
}

// rollback_slot_save reverses every state mutation made by a save attempt that failed
// after snapshot creation: snapshot + page ref_counts + recurrent tape frame, captured GDN
// milestone, and newly persisted disk pages. Existing page contents/state are preserved
// (unlike release_snapshot, which may free pages whose ref_count reaches zero).
fn (mut h Handler) rollback_slot_save(snapshot_id int, gdn_milestone_id int, delete_disk_hashes []u64, tape_before []kv.RecurrentTapeFrame) {
	mut pt_ref := h.pt
	mut sched_ref := h.sched
	mut disk_ref := h.disk
	if snapshot_id > 0 || gdn_milestone_id >= 0 {
		h.run_serialized(fn [mut pt_ref, mut sched_ref, snapshot_id, gdn_milestone_id, tape_before] () {
			if snapshot_id > 0 {
				if snap := pt_ref.snapshots[snapshot_id] {
					for pid in snap.page_ids {
						if pid >= 0 && pid < pt_ref.pages.len && pt_ref.pages[pid].ref_count > 0 {
							pt_ref.pages[pid].ref_count--
						}
					}
					pt_ref.snapshots.delete(snapshot_id)
					pt_ref.recurrent_tape.frames = tape_before.clone()
				}
			}
			if gdn_milestone_id >= 0 && sched_ref != unsafe { nil } {
				sched_ref.gdn_milestones.evict_slot(gdn_milestone_id)
			}
		})
	}
	if disk_ref != unsafe { nil } {
		for ph in delete_disk_hashes {
			_ = disk_ref.delete_page(ph)
		}
	}
}

fn (h &Handler) slot_save_dir() string {
	if h.disk != unsafe { nil } && h.disk.dir.len > 0 {
		return os.join_path(h.disk.dir, 'slots')
	}
	return os.join_path(os.temp_dir(), 'esv_slots')
}
