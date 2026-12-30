// Slot save transactional regression tests: path/name/disk-capacity failures and manifest
// write failures must leave zero residual snapshot, GDN milestone, disk page, or page-ref
// state (and preserve existing page data / recurrent tape).
module integration

import config
import kv.core
import kv.gdn
import net.http
import os
import scheduler.core as sched_core
import server.http as srv_http

fn sst_post(url string, body string) http.Request {
	return http.Request{
		method: .post
		url:    url
		header: http.new_header(key: .content_type, value: 'application/json')
		data:   body
	}
}

fn test_slot_save_failures_leave_zero_residual_state() {
	for phase in ['path_symlink', 'manifest_fail', 'disk_capacity'] {
		tmp_root := os.join_path(os.temp_dir(), 'esv_slot_tx_${os.getpid()}_${phase}')
		os.rmdir_all(tmp_root) or {}
		disk_dir := os.join_path(tmp_root, 'disk')
		mut cs := config.new_config_store(config.RuntimeConfig{
			served_name:    'slot-tx-test'
			disk_tier_path: disk_dir
			disk_cache_mb:  1
		})
		mut pt := core.new_page_table(16, 256, true, true)
		mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{ dry_run: true })
		defer {
			if h.owner != unsafe { nil } {
				h.owner.stop()
				h.owner = unsafe { nil }
			}
			if h.pt != unsafe { nil } && h.pt.disk_tier != unsafe { nil } {
				h.pt.disk_tier.close_all()
			}
			os.rmdir_all(tmp_root) or {}
		}
		// Seed a live page and a scheduler job with GDN state so both a snapshot and a
		// captured GDN milestone would be created by a save attempt.
		payload := if phase == 'disk_capacity' {
			[]u8{len: 2 * 1024 * 1024, init: u8(0x5a)}
		} else {
			[]u8{len: 16, init: u8(0x33)}
		}
		h.pt.pages[0].state = .fp16_tail
		h.pt.pages[0].ref_count = 1
		h.pt.pages[0].owner_count = 1
		h.pt.pages[0].seq_id = 3
		h.pt.pages[0].phash = u64(0x1122334455667788)
		h.pt.pages[0].tok_count = 8
		h.pt.pages[0].data = payload.clone()
		h.pt.seq_pages[3] = [0]
		h.pt.seq_lens[3] = 8
		h.sched.jobs << sched_core.Job{
			id:        3
			seq_len:   8
			gdn_slot:  0
			page_ids:  [0]
			gdn_state: gdn.GdnSlotState{
				conv_state: [f32(1.5)]
				ssm_state:  [f32(-2.5)]
			}
		}
		slots_dir := os.join_path(disk_dir, 'slots')
		os.mkdir_all(slots_dir) or { panic(err) }
		mut fname := 'slot_${phase}.json'
		if phase == 'path_symlink' {
			target := os.join_path(tmp_root, 'target.json')
			os.write_file(target, '{}') or { panic(err) }
			os.symlink(target, os.join_path(slots_dir, fname)) or { panic(err) }
		} else if phase == 'manifest_fail' {
			// write_slot_manifest_atomic creates <slot_file>.tmp with os.create; a directory
			// at that exact tmp path forces the failure AFTER snapshot+milestone+disk put.
			os.mkdir(os.join_path(slots_dir, fname + '.tmp'), os.MkdirParams{ mode: 0o700 }) or {
				panic(err)
			}
		}
		req := sst_post('/slots/3?action=save', '{"filename":"${fname}"}')
		resp := h.handle(req)
		if phase == 'path_symlink' {
			assert resp.status_code == 400, '${phase}: expected 400 invalid_slot_path, got ${resp.status_code}: ${resp.body}'
			assert resp.body.contains('invalid_slot_path')
		} else if phase == 'disk_capacity' {
			assert resp.status_code == 500, '${phase}: expected 500 disk persist failure, got ${resp.status_code}: ${resp.body}'
			assert resp.body.contains('slot_disk_persist_failed')
		} else {
			assert resp.status_code == 500, '${phase}: expected 500 manifest failure, got ${resp.status_code}: ${resp.body}'
			assert resp.body.contains('slot_save_failed')
		}
		// Zero residual state: no snapshot, no GDN milestone, no disk page, no slot_saves
		// entry, no manifest file.
		assert h.pt.snapshots.len == 0, '${phase}: snapshot leaked'
		assert h.sched.gdn_milestones.count() == 0, '${phase}: gdn milestone leaked'
		assert h.pt.disk_tier.stats().total_pages == 0, '${phase}: disk page leaked'
		assert h.pt.disk_tier.stats().used_bytes == 0, '${phase}: disk bytes leaked'
		h.admin_st.mu.@lock()
		saved_n := h.admin_st.slot_saves.len
		h.admin_st.mu.unlock()
		assert saved_n == 0, '${phase}: slot_saves entry leaked'
		if phase != 'path_symlink' {
			assert !os.exists(os.join_path(slots_dir, fname)), '${phase}: manifest file created on failed save'
		}
		// Live page state, payload and tape are restored exactly.
		p := h.pt.pages[0]
		assert p.state == .fp16_tail, '${phase}: page state changed to ${p.state}'
		assert p.phash == u64(0x1122334455667788)
		assert p.data == payload, '${phase}: page payload changed or freed'
		assert p.ref_count == 1, '${phase}: page ref_count leaked (${p.ref_count})'
		assert h.pt.recurrent_tape.frames.len == 0, '${phase}: recurrent tape frame leaked'
	}
}

fn test_slot_save_success_and_erase_still_release_everything() {
	tmp_root := os.join_path(os.temp_dir(), 'esv_slot_ok_${os.getpid()}')
	os.rmdir_all(tmp_root) or {}
	disk_dir := os.join_path(tmp_root, 'disk')
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:    'slot-ok-test'
		disk_tier_path: disk_dir
		disk_cache_mb:  4
	})
	mut pt := core.new_page_table(16, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{ dry_run: true })
	defer {
		if h.owner != unsafe { nil } {
			h.owner.stop()
			h.owner = unsafe { nil }
		}
		if h.pt != unsafe { nil } && h.pt.disk_tier != unsafe { nil } {
			h.pt.disk_tier.close_all()
		}
		os.rmdir_all(tmp_root) or {}
	}
	h.pt.pages[0].state = .fp16_tail
	h.pt.pages[0].ref_count = 1
	h.pt.pages[0].owner_count = 1
	h.pt.pages[0].seq_id = 4
	h.pt.pages[0].phash = u64(0x8877665544332211)
	h.pt.pages[0].tok_count = 8
	h.pt.pages[0].data = [u8(1), 2, 3, 4, 5, 6, 7, 8]
	h.pt.seq_pages[4] = [0]
	h.pt.seq_lens[4] = 8
	h.sched.jobs << sched_core.Job{
		id:        4
		seq_len:   8
		gdn_slot:  0
		page_ids:  [0]
		gdn_state: gdn.GdnSlotState{
			conv_state: [f32(0.25)]
			ssm_state:  [f32(0.75)]
		}
	}
	resp := h.handle(sst_post('/slots/4?action=save', '{"filename":"ok.json"}'))
	assert resp.status_code == 200, 'successful save failed: ${resp.body}'
	assert h.pt.snapshots.len == 1
	assert h.sched.gdn_milestones.count() == 1
	assert h.pt.disk_tier.stats().total_pages == 1
	assert os.exists(os.join_path(disk_dir, 'slots', 'ok.json'))
	erase := h.handle(sst_post('/slots/4?action=erase', '{}'))
	assert erase.status_code == 200
	assert h.pt.snapshots.len == 0
	assert h.pt.pages[0].state == .fp16_tail && h.pt.pages[0].ref_count == 1
	assert !os.exists(os.join_path(disk_dir, 'slots', 'ok.json'))
}
