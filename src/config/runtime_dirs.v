module config

import os

#include <stdlib.h>
#include <sys/stat.h>

fn C.mkdtemp(template &char) &char
fn C.chmod(path &char, mode u32) int
fn C.geteuid() u32

pub fn private_runtime_base_dir() string {
	xdg := os.getenv('XDG_RUNTIME_DIR').trim_space()
	if xdg.len > 0 && os.is_abs_path(xdg) && os.is_dir(xdg) {
		return os.join_path(xdg, 'engine-synthesis')
	}
	return os.join_path(os.temp_dir(), 'engine-synthesis-${C.geteuid()}')
}

fn is_path_within(path string, base string) bool {
	norm_path := os.norm_path(path).trim_right('/')
	norm_base := os.norm_path(base).trim_right('/')
	if norm_base.len == 0 {
		return norm_path.starts_with('/') || norm_path.len == 0
	}
	return norm_path == norm_base || norm_path.starts_with('${norm_base}/')
}

pub fn private_cache_base_dir() string {
	xdg_rt := os.getenv('XDG_RUNTIME_DIR').trim_space()
	xdg_cache := os.getenv('XDG_CACHE_HOME').trim_space()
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
	home := os.getenv('HOME').trim_space()
	if home.len > 0 && os.is_abs_path(home) && os.is_dir(home) {
		return os.join_path(home, '.cache', 'engine-synthesis')
	}
	return os.join_path(os.temp_dir(), 'engine-synthesis-cache-${C.geteuid()}')
}

pub fn ensure_private_dir(path string) !string {
	if path.len == 0 {
		return error('empty private dir path')
	}
	os.mkdir_all(path)!
	if os.is_link(path) {
		return error('refusing symlink runtime directory: ${path}')
	}
	C.chmod(path.str, 0o700)
	return path
}

pub fn create_private_temp_dir(prefix string) !string {
	safe_pfx := prefix.replace('/', '_').replace('..', '_')
	tmpl := os.join_path(os.temp_dir(), '${safe_pfx}-XXXXXX').bytes()
	mut buf := tmpl.clone()
	buf << 0
	res := C.mkdtemp(&char(buf.data))
	if res == unsafe { nil } {
		return error('mkdtemp failed for prefix ${safe_pfx}')
	}
	dir := unsafe { cstring_to_vstring(res) }
	C.chmod(dir.str, 0o700)
	return dir
}
