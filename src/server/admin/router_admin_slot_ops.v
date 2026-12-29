module admin
import server.infra
import contracts

import json2
import os
import sys

fn write_slot_manifest_atomic(slot_file string, manifest string) ! {
	tmp_path := '${slot_file}.tmp'
	mut f := os.create(tmp_path)!
	f.write_string(manifest) or {
		f.close()
		os.rm(tmp_path) or {}
		return err
	}
	f.flush()
	if sys.fsync(f.fd) != 0 {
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

pub struct SlotSaveMeta {
pub:
	snapshot_id int
	filename    string
	num_toks    int
	gdn_slot    int
	page_count  int
	page_hashes []string
}

pub fn encode_slot_save_meta(m SlotSaveMeta) string {
	mut h_arr := []string{cap: m.page_hashes.len}
	for hs in m.page_hashes {
		h_arr << infra.jstr(hs)
	}
	return '{"snapshot_id":${m.snapshot_id},"filename":${infra.jstr(m.filename)},"num_toks":${m.num_toks},"gdn_slot":${m.gdn_slot},"page_count":${m.page_count},"page_hashes":[${h_arr.join(',')}]}'
}

fn decode_slot_save_meta(raw string) ?SlotSaveMeta {
	if raw.len == 0 {
		return none
	}
	m := infra.decode_json_object(raw) or {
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
fn (mut a AdminHandler) rollback_slot_save(snapshot_id int, gdn_milestone_id int, delete_disk_hashes []u64, tape_before []contracts.RecurrentTapeFrame) {
	if a.rollback_slot_save_fn != unsafe { nil } {
		a.rollback_slot_save_fn(snapshot_id, gdn_milestone_id, delete_disk_hashes, tape_before)
	}
}

fn (a &AdminHandler) slot_save_dir() string {
	if a.slot_save_base_dir.len > 0 {
		return os.join_path(a.slot_save_base_dir, 'slots')
	}
	return os.join_path(os.temp_dir(), 'esv_slots')
}
