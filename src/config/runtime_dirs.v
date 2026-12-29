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
	os.mkdir_all(path)!
	if os.is_link(path) {
		return error('refusing symlink runtime directory: ${path}')
	}
	os.chmod(path, 0o700)!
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
