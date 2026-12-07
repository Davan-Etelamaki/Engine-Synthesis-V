module substrate

import os

pub struct HostCapabilities {
pub:
	gpu_name         string = 'RTX PRO 6000 Blackwell'
	compute_cap      string = '12.0'
	vram_gib         f64    = 95.6
	host_ram_gib     f64    = 124.0
	nvme_table_ready bool
}

pub fn check_volume_ready(path string) bool {
	return os.exists(path)
}

pub fn probe_host(model_dir string) HostCapabilities {
	return HostCapabilities{
		nvme_table_ready: check_volume_ready(os.join_path(model_dir, 'ngram_embedding.safetensors'))
	}
}
