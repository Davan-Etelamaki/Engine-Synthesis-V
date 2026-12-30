module config

import crypto.rand
import encoding.hex
import os
import sync

pub struct RuntimeDirsEnv {
pub:
	xdg_runtime_dir string
	xdg_cache_home  string
	home            string
}

struct RuntimeDirsEnvState {
mut:
	mu  sync.Mutex
	env RuntimeDirsEnv
}

const runtime_dirs_env_state = &RuntimeDirsEnvState{}

fn runtime_dirs_env_state_ref() &RuntimeDirsEnvState {
	return unsafe { runtime_dirs_env_state }
}

pub fn set_runtime_dirs_env(env RuntimeDirsEnv) {
	mut st := runtime_dirs_env_state_ref()
	st.mu.@lock()
	st.env = RuntimeDirsEnv{
		xdg_runtime_dir: env.xdg_runtime_dir.trim_space()
		xdg_cache_home:  env.xdg_cache_home.trim_space()
		home:            env.home.trim_space()
	}
	st.mu.unlock()
}

pub fn get_runtime_dirs_env() RuntimeDirsEnv {
	st := runtime_dirs_env_state_ref()
	st.mu.@lock()
	env := st.env
	st.mu.unlock()
	return env
}

pub fn private_runtime_base_dir_for(env RuntimeDirsEnv) string {
	xdg := env.xdg_runtime_dir.trim_space()
	if xdg.len > 0 && os.is_abs_path(xdg) && os.is_dir(xdg) {
		return os.join_path(xdg, 'engine-synthesis')
	}
	return os.join_path(os.temp_dir(), 'engine-synthesis-${os.geteuid()}')
}

pub fn private_runtime_base_dir() string {
	return private_runtime_base_dir_for(get_runtime_dirs_env())
}

fn is_path_within(path string, base string) bool {
	norm_path := os.norm_path(path).trim_right('/')
	norm_base := os.norm_path(base).trim_right('/')
	if norm_base.len == 0 {
		return norm_path.starts_with('/') || norm_path.len == 0
	}
	return norm_path == norm_base || norm_path.starts_with('${norm_base}/')
}

pub fn private_cache_base_dir_for(env RuntimeDirsEnv) string {
	xdg_rt := env.xdg_runtime_dir.trim_space()
	xdg_cache := env.xdg_cache_home.trim_space()
	if xdg_cache.len > 0 && os.is_abs_path(xdg_cache) {
		mut inside_rt := false
		if xdg_rt.len > 0 && os.is_abs_path(xdg_rt) {
			if is_path_within(xdg_cache, xdg_rt) {
				inside_rt = true
			} else if os.exists(xdg_cache) && os.exists(xdg_rt)
				&& is_path_within(os.real_path(xdg_cache), os.real_path(xdg_rt)) {
				inside_rt = true
			}
		}
		if !inside_rt {
			return os.join_path(xdg_cache, 'engine-synthesis')
		}
	}
	home := env.home.trim_space()
	if home.len > 0 && os.is_abs_path(home) && os.is_dir(home) {
		return os.join_path(home, '.cache', 'engine-synthesis')
	}
	return os.join_path(os.temp_dir(), 'engine-synthesis-cache-${os.geteuid()}')
}

pub fn private_cache_base_dir() string {
	return private_cache_base_dir_for(get_runtime_dirs_env())
}

pub fn ensure_private_dir(path string) !string {
	if path.len == 0 {
		return error('empty private dir path')
	}
	if os.is_link(path) {
		return error('refusing symlink runtime directory: ${path}')
	}
	os.mkdir_all(path)!
	if os.is_link(path) {
		return error('refusing symlink runtime directory: ${path}')
	}
	os.chmod(path, 0o700)!
	st := os.lstat(path)!
	if st.get_filetype() != .directory || (st.mode & 0o077) != 0 {
		return error('private dir verification failed: ${path}')
	}
	return path
}

pub fn create_private_temp_dir(prefix string) !string {
	safe_pfx := prefix.replace('/', '_').replace('..', '_')
	for _ in 0 .. 64 {
		rnd := rand.bytes(8)!
		dir := os.join_path(os.temp_dir(), '${safe_pfx}-${hex.encode(rnd)}')
		os.mkdir(dir, mode: 0o700) or {
			if os.is_exist(err) {
				continue
			}
			return error('mkdir temp failed for prefix ${safe_pfx}: ${err}')
		}
		os.chmod(dir, 0o700) or {
			os.rmdir(dir) or {
				eprintln('[config] WARN: cleanup rmdir failed for ${dir}: ${err}')
			}
			return error('chmod temp dir failed for prefix ${safe_pfx}: ${err}')
		}
		return dir
	}
	return error('mkdir temp exhausted retries for prefix ${safe_pfx}')
}

// effective_vram_reserve_gib computes the default proportional VRAM reserve:
// max(1.5 GiB, total_vram_gib / 32.0) when explicit_reserve_gib <= 0, honoring
// any explicit positive --vram-reserve-gib override.
pub fn effective_vram_reserve_gib(explicit_reserve_gib f64, total_vram_gib f64) f64 {
	if explicit_reserve_gib > 0.0 {
		return explicit_reserve_gib
	}
	prop := total_vram_gib / 32.0
	return if prop > 1.5 { prop } else { 1.5 }
}

// validate_startup_kv_codec rejects unimplemented GPU KV codecs at startup
// instead of silently falling back to NVFP4.
pub fn validate_startup_kv_codec(raw string) ! {
	c := raw.trim_space().to_lower()
	if c in ['nvfp4', 'fp16'] {
		return
	}
	return error('unsupported --kv-codec "${raw}": only implemented GPU paged KV codecs (nvfp4, fp16) are supported at startup')
}

pub fn apply_prefill_profile(mut cfg RuntimeConfig, raw_profile string) ! {
	apply_prefill_profile_fp4(mut cfg, raw_profile, true)!
}

fn apply_prefill_profile_fp4(mut cfg RuntimeConfig, raw_profile string, prefill_nvfp4 bool) ! {
	p := raw_profile.trim_space().to_lower()
	match p {
		'balanced', 'default' {
			cfg.prefill_profile = 'balanced'
			cfg.chunk_size = 16384
			cfg.shared_chunk_size = 4096
			cfg.prefill_yield_chunks = 0
			cfg.prefill_nvfp4_enabled = prefill_nvfp4
			cfg.sloweave_target_itl_ms = 150
		}
		'low_latency', 'interactive', 'latency' {
			cfg.prefill_profile = 'low_latency'
			cfg.chunk_size = 4096
			cfg.shared_chunk_size = 2048
			cfg.prefill_yield_chunks = 2
			cfg.prefill_nvfp4_enabled = prefill_nvfp4
			cfg.sloweave_target_itl_ms = 50
		}
		'throughput', 'batch', 'max_throughput' {
			cfg.prefill_profile = 'throughput'
			cfg.chunk_size = 32768
			cfg.shared_chunk_size = 8192
			cfg.prefill_yield_chunks = 0
			cfg.prefill_nvfp4_enabled = prefill_nvfp4
			cfg.sloweave_target_itl_ms = 250
		}
		'eco', 'memory', 'low_mem' {
			cfg.prefill_profile = 'eco'
			cfg.chunk_size = 2048
			cfg.shared_chunk_size = 1024
			cfg.prefill_yield_chunks = 4
			cfg.prefill_nvfp4_enabled = prefill_nvfp4
			cfg.sloweave_target_itl_ms = 200
		}
		else {
			return error(tag_violation('prefill_profile must be balanced, low_latency, throughput, or eco: ${raw_profile}',
				'prefill_profile', 'enum_values', '{"enum_values":["balanced","low_latency","throughput","eco"]}'))
		}
	}
	if cfg.chunk_size > cfg.max_seq_len {
		cfg.chunk_size = cfg.max_seq_len
	}
	if cfg.shared_chunk_size > cfg.chunk_size {
		cfg.shared_chunk_size = cfg.chunk_size
	}
}

pub fn apply_demo_tiny_defaults(mut cfg RuntimeConfig) {
	cfg.demo_tiny = true
	if cfg.served_name == 'engine-synthesis' || cfg.served_name.len == 0 {
		cfg.served_name = 'esv-demo-tiny'
	}
	cfg.model_dir = ''
	cfg.max_batch_size = 2
	cfg.contexts = 2
	cfg.max_seq_len = 2048
	cfg.chunk_size = 512
	cfg.shared_chunk_size = 256
	cfg.sysmem_kv_mb = 64
	cfg.sysmem_recurrent_mb = 16
	cfg.sysmem_multimodal_mb = 16
	cfg.disk_cache_mb = 0
	cfg.disk_tier_limit_gb = 0
	cfg.warmup = false
}

pub fn effective_sealkv_max_splits(cfg RuntimeConfig) i32 {
	if cfg.async_attn_max_splits > 0 {
		return i32(cfg.async_attn_max_splits)
	}
	if cfg.async_attn_enabled {
		return i32(32)
	}
	return i32(0)
}
