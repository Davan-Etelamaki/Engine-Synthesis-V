module recovery

import os

pub enum FaultAction {
	reap_job
	quarantine_store
	reset_cuda_graph
	graceful_drain
}

pub struct FaultRecord {
pub:
	job_id  int
	stage   string
	message string
	action  FaultAction
}

pub fn quarantine_corrupt_file(path string, backup_dir string) !string {
	if !os.exists(path) {
		return error('missing target to quarantine: ${path}')
	}
	os.mkdir_all(backup_dir)!
	dst := os.join_path(backup_dir, os.file_name(path) + '.corrupt')
	os.mv(path, dst)!
	return dst
}

pub fn decide_recovery(stage string) FaultAction {
	return match stage {
		'cuda_graph_capture' { .reset_cuda_graph }
		'mmap_store_load' { .quarantine_store }
		'shutdown' { .graceful_drain }
		else { .reap_job }
	}
}
